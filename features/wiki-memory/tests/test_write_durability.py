"""Process loss and concurrency at the real immutable-image/SQLite boundary."""
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
import os
import unittest

from wiki_memory.loop import End, Call, encode, run
from wiki_memory.model_image import Images, ModelImage, digest, canonical
from wiki_memory.row_map import Layout, Span
from wiki_memory.image_publish import stage_page
from wiki_memory.store import Store, Conflict

from io import BytesIO

OWNER="durability"
MODEL="a"*64
PUBLIC=Call("external","deliver","{}")
REQUEST={"model":"qwen4","messages":[{"role":"user","content":"new"}],
         "tools":[{"type":"function","function":{"name":"deliver","parameters":{"type":"object"}}}]}


def token_digest(pages):
    return digest(canonical(list(pages.items())))


def publish_image(depot,pages,revision):
    value=canonical(pages)
    page_id,page=stage_page(depot,1,BytesIO(value),BytesIO(b"projection"))
    return depot.seal(ModelImage(Layout((Span(page_id,0,1,0),)),{page_id:page},
                      depot.put_bytes(value),token_digest(pages),MODEL,revision))


def workflow(db,depot,body,hook):
    calls=iter([Call("write","wiki__replace",encode(
         {"title":"rule","old_string":"old","new_string":body})), PUBLIC])

    def backend(_):
        yield End("tool_calls",(next(calls),))

    class Publisher:
        def prepare(self,namespace,original,pages,receipts):
            hook("before-image")
            sha=publish_image(depot,pages,original.revision+1)
            hook("after-image")
            return sha

    return run(db,OWNER,REQUEST,backend,publisher=Publisher())


def lose_process(root,phase):
    class CrashStore(Store):
        def commit(self,*args,**kwargs):
            result=super().commit(*args,**kwargs)
            if phase=="after-cas":
                os._exit(73)
            return result

    def stop(label):
        if label==phase:
            os._exit(73)

    db=CrashStore(root/"wiki.db")
    for item in workflow(db,Images(root/"objects",OWNER),"new",stop):
        if isinstance(item,End):
            (root/"successful-terminal").touch()


class NativeWriteDurability(unittest.TestCase):
    def baseline(self,root):
        self.db=Store(root/"wiki.db")
        self.depot=Images(root/"objects",OWNER)
        pages={"rule":"old"}
        self.db.commit(OWNER,self.db.read(OWNER),pages,
                       model_image=publish_image(self.depot,pages,1))

    def assert_coherent(self,revision,body):
        current=self.db.read(OWNER)
        self.assertEqual((current.revision,current.pages),(revision,{"rule":body}))
        image=self.depot.load(current.model_image,revision=revision,model=MODEL,
                              token_digest=token_digest(current.pages))
        with self.depot.open(image.recurrent) as stream:
            self.assertEqual(stream.read(),canonical(current.pages))

    def test_loss_before_sql_rollback_and_loss_after_sql_remains_committed(self):
        for phase in ("before-image","after-image","after-cas"):
            with self.subTest(phase=phase), TemporaryDirectory() as tmp:
                root=Path(tmp)
                self.baseline(root)
                child=get_context("spawn").Process(target=lose_process,args=(root,phase))
                child.start()
                child.join(10)
                if child.is_alive():
                    child.terminate()
                    child.join()
                self.assertEqual(child.exitcode,73)
                self.assertFalse((root/"successful-terminal").exists())
                if phase=="after-cas":
                    self.assert_coherent(2,"new")
                    self.assertEqual(len(self.db.audit(OWNER,2)),1)
                else:
                    self.assert_coherent(1,"old")
                    self.assertFalse(self.db.audit(OWNER,2))

    def test_two_writers_and_independent_reader(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.baseline(root)
            staged=Barrier(3,timeout=10)
            release=Barrier(3,timeout=10)
            results={}

            def pause(phase):
                if phase=="after-image":
                    staged.wait()
                    release.wait()

            def worker(body):
                try:
                    results[body]=list(workflow(Store(root/"wiki.db"),self.depot,body,pause))
                except Exception as exc:
                    results[body]=exc

            threads=[Thread(target=worker,args=(body,),daemon=True) for body in ("allow","deny")]
            for thread in threads:
                thread.start()
            staged.wait()
            self.assert_coherent(1,"old")  # both images durable; neither won yet
            release.wait()
            for thread in threads:
                thread.join(10)
                self.assertFalse(thread.is_alive())
            winner,=tuple(body for body,result in results.items() if isinstance(result,list))
            loser,=tuple(result for result in results.values() if isinstance(result,Conflict))
            self.assertEqual(results[winner],[End("tool_calls",(PUBLIC,))])
            self.assertIsInstance(loser,Conflict)
            self.assert_coherent(2,winner)
            self.assertEqual(len(self.db.audit(OWNER,2)),1)

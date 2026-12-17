"""Verified page-local edit coordinates from two native Wiki projections."""
from dataclasses import dataclass

from .row_map import Layout
from .loop import Call, MAINTENANCE, PREFIX, encode, execute, strict_arguments


@dataclass(frozen=True)
class Edit:
    first: int
    old_end: int
    new_end: int
    # Next intact page can have a neighboring-context dependency. Its
    # repair is explicitly represented, not silently counted as a cache hit.
    old_repair_end: int
    new_repair_end: int
    old_tokens: int
    new_tokens: int

    def apply(self,old,donors):
        if not isinstance(old,Layout) or len(old)!=self.old_tokens:
            raise ValueError("base image does not have the planned native rows")
        donors=tuple(donors)
        if sum(s.count for s in donors)!=self.new_repair_end-self.first:
            raise ValueError("compiled donor does not cover the planned edited/repair range")
        result=old.splice(self.first,self.old_repair_end,donors)
        if len(result)!=self.new_tokens:
            raise AssertionError("logical row count did not survive the edit")
        return result


def plan(old,new,title,*,op,repair_tokens=0):
    """Match exact native IDs; reject mutations outside the declared page."""
    if type(repair_tokens) is not int or repair_tokens<0:
        raise ValueError("invalid bounded seam repair budget")
    prev,post=old.ids,new.ids
    before={k:(a,b) for k,a,b in old.pages}
    after={k:(a,b) for k,a,b in new.pages}
    # All other titles retain order and exact native content. A one-row
    # tokenizer boundary change may be covered by the explicit seam repair.
    if tuple(k for k in before if k!=title)!=tuple(k for k in after if k!=title):
        raise ValueError("other Wiki pages changed ordering")
    if op=="create":
        if title in before or title not in after:
            raise ValueError("invalid Wiki create layout")
    elif op=="delete":
        if title not in before or title in after:
            raise ValueError("invalid Wiki delete layout")
    elif op=="replace":
        if title not in before or title not in after:
            raise ValueError("invalid Wiki replace layout")
    else:
        raise ValueError("unknown mutable Wiki operation")
    if op=="delete":
        # Identical role/tool headers can let an unrestricted LCP legally
        # describe the same token string by deleting the next page's header.
        # The physical rows are contextual, so that is not the same edit.
        first,end_old=before[title]
        if not after:
            first=min(first,new.controls)
        end_new=first
        exact=prev[:first]==post[:first] and prev[end_old:]==post[end_new:]
    elif op=="create":
        first,end_new=after[title]
        if not before:
            first=min(first,old.controls)
        end_old=first
        exact=prev[:first]==post[:first] and prev[end_old:]==post[end_new:]
    else:
        exact=False
    if not exact:
        first=0
        while first<min(len(prev),len(post)) and prev[first]==post[first]:
            first+=1
        end_old,end_new=len(prev),len(post)
        while end_old>first and end_new>first and prev[end_old-1]==post[end_new-1]:
            end_old-=1
            end_new-=1
        if first==end_old==end_new:
            raise ValueError("no changed native Wiki tokens")
        old_span=before.get(title,(first,first))
        new_span=after.get(title,(first,first))
        if (first < min(old_span[0],new_span[0])-1 or end_old>old_span[1]+1
                or end_new>new_span[1]+1):
            raise ValueError("a local Wiki operation changed token rows outside its page")
    repair=min(repair_tokens,len(prev)-end_old,len(post)-end_new)
    return Edit(first,end_old,end_new,end_old+repair,end_new+repair,len(prev),len(post))


@dataclass(frozen=True)
class VerifiedMutation:
    operation: str
    title: str
    call: Call
    receipt: str
    before: tuple[tuple[str,str],...]
    after: tuple[tuple[str,str],...]


def verify_receipts(original, expected, receipts):
    """Compile the real maintenance receipts, rejecting partial or fabricated histories."""
    pages=dict(original)
    steps=[]
    for item in receipts:
        call=item.call
        if call.name not in MAINTENANCE or call.name==PREFIX+"keep":
            raise ValueError("not a native Wiki mutation")
        before=tuple(pages.items())
        result=execute(pages,call)
        if not result["ok"] or encode(result)!=item.receipt:
            raise ValueError("native Wiki receipt differs from the authoritative mutation")
        steps.append(VerifiedMutation(call.name.removeprefix(PREFIX),
                     strict_arguments(call.arguments)["title"],call,item.receipt,before,tuple(pages.items())))
    if tuple(pages.items())!=tuple(expected.items()):
        raise ValueError("native Wiki mutations do not describe the requested revision")
    return tuple(steps)

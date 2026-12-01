#pragma once

#include "cold_archive.hpp"

namespace herd::leapquant::sage::probe::cold_archive {

// CPU ownership integration only. Input is an exclusively owned,
// already independently qualified dense read; no raw route or GPU.
class HostOwner final {
public:
    class Reader {
        friend class HostOwner;
        std::shared_ptr<const Bytes> data_;
        r::Borrow token_{};
    public:
        Reader()=default;
        Reader(const Reader&)=delete;
        Reader& operator=(const Reader&)=delete;
        Reader(Reader&&)=default;
        Reader& operator=(Reader&&)=delete;
        View bytes() const {return data_?View(*data_):View{};}
    };
    HostOwner(Subject expected,Bytes&& approved_dense,const r::Pin& past_pin,Digest sha)
        :subject_(expected),past_pin_(past_pin),sha_(sha),gate_(expected.key) {
        validate(subject_);
        need(sha_&&approved_dense.size()==r::dense_bytes&&nonzero(past_pin_)&&
            sha_(View(approved_dense).first(r::exact_past))==past_pin_,"wrong dense owner source");
        dense_=std::make_shared<const Bytes>(std::move(approved_dense));
    }
    HostOwner(const HostOwner&)=delete;
    HostOwner& operator=(const HostOwner&)=delete;
    r::Status borrow(r::Key key,Reader& out) noexcept {
        if(out.data_||!dense_)return r::Status::busy;
        const auto result=gate_.borrow(key,out.token_);
        if(result==r::Status::ok)out.data_=dense_;
        return result;
    }
    r::Status retire(Reader& done) noexcept {
        if(!done.data_||done.data_!=dense_)return r::Status::stale;
        // This is the actual final CPU consumer; there is no device loan.
        const auto result=gate_.retire(done.token_,true);
        if(result==r::Status::ok)done.data_.reset();
        return result;
    }
    r::Status seal_verified(const Bytes& frame,const r::Pin& archive_pin,
                            std::uint64_t recording,bool externally_full_verified) {
        if(!dense_||!externally_full_verified)return r::Status::invalid;
        const auto past=validate_frame(frame,subject_,archive_pin,sha_);
        if(!std::equal(past.begin(),past.end(),dense_->begin())||sha_(past)!=past_pin_)
            return r::Status::invalid;
        return gate_.seal({subject_.key,archive_pin,recording,2,2,0,true,true,true,true},frame);
    }
    r::Status evict() noexcept {
        if(!dense_||dense_.use_count()!=1)return r::Status::busy;
        const auto allowed=gate_.permit_release();
        if(allowed!=r::Status::ok)return allowed;
        std::weak_ptr<const Bytes> before=dense_;
        dense_.reset();  // last owner synchronously destroys vector backing
        reclaimed_=before.expired();
        return gate_.release_complete(reclaimed_);
    }
    r::Status restore(r::Key candidate,std::uint64_t recording) {
        const auto retained=gate_.archive();
        if(!retained||dense_)return r::Status::busy;
        const auto allowed=gate_.start_restore(candidate);
        if(allowed!=r::Status::ok)return allowed; // never decode a stale request
        try {
            const auto old=Subject{retained->key,subject_.source,subject_.trajectory};
            auto fresh=std::make_shared<const Bytes>(decode(retained->bytes,old,retained->digest,past_pin_,sha_));
            const auto result=gate_.finish_restore({candidate,retained->digest,recording,true,true,true,true});
            if(result==r::Status::ok)dense_=std::move(fresh);
            return result;
        } catch(...) {
            (void)gate_.finish_restore({candidate,retained->digest,recording,false,false,false,false});
            throw;
        }
    }
    r::Gate::Loan archive() const noexcept {return gate_.archive();}
    std::size_t dense_bytes_owned() const noexcept {return dense_?dense_->size():0;}
    std::size_t archive_bytes_owned() const noexcept {return gate_.retained_archive_bytes();}
    bool old_dense_reclaimed() const noexcept {return reclaimed_;}
private:
    Subject subject_;
    r::Pin past_pin_;
    Digest sha_;
    r::Gate gate_;
    std::shared_ptr<const Bytes> dense_;
    bool reclaimed_=false;
};

} // namespace herd::leapquant::sage::probe::cold_archive

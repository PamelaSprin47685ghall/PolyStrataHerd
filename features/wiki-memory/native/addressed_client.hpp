#pragma once
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace herd_wiki_diagnostic {
inline void addressed_call(const char* path, const std::string& input, const std::string& output) {
    if (!path || *path != '/' || std::strlen(path) >= sizeof(sockaddr_un::sun_path) ||
        input.size() > 4096 || output.size() > 4096)
        throw std::runtime_error("invalid local addressed QSA worker endpoint");
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) throw std::runtime_error("could not open addressed QSA socket");
    struct Close { int fd; ~Close() { close(fd); } } closer{fd};
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strcpy(addr.sun_path, path);
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
        throw std::runtime_error("could not connect to addressed QSA worker");
#ifdef SO_PEERCRED
    struct ucred peer{};
    socklen_t len = sizeof(peer);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) || peer.uid != getuid())
        throw std::runtime_error("addressed QSA worker UID mismatch");
#endif
    timeval deadline{120,0};
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &deadline, sizeof(deadline)) < 0)
        throw std::runtime_error("could not set addressed QSA worker deadline");
    auto send_all = [&](const void* data, size_t count) {
        const auto* p = static_cast<const uint8_t*>(data);
        while (count) {
            const auto sent = send(fd,p,count,MSG_NOSIGNAL);
            if (sent < 0 && errno == EINTR) continue;
            if (sent <= 0) throw std::runtime_error("addressed QSA worker request failed");
            p += sent;
            count -= (size_t) sent;
        }
    };
    const uint32_t sizes[] = {(uint32_t) input.size(), (uint32_t) output.size()};
    send_all(sizes,sizeof sizes);
    send_all(input.data(),input.size());
    send_all(output.data(),output.size());
    char status = 0;
    ssize_t got;
    do { got = recv(fd,&status,1,0); } while (got < 0 && errno == EINTR);
    if (got != 1 || status != '1')
        throw std::runtime_error("addressed QSA worker did not accept the request");
}
}

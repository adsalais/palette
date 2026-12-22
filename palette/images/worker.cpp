
// Refgen's optional Linux worker. The parent owns a single compatible context.
// Keep the original CLI parser, image preparation, generation and output writer.
// Use a private fd for replies because third-party libraries also print to stdout.
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

int main(int argc, const char* argv[]) {
    if (argc != 3 || std::string(argv[1]) != "--refgen-worker-v1")
        return refgen_run(argc, argv, false);
    const int reply = std::atoi(argv[2]);
    for (;;) {
        std::string count;
        if (!std::getline(std::cin, count, '\0')) return 0;
        const int n = std::atoi(count.c_str());
        if (n <= 0 || n > 128) return 2;
        std::vector<std::string> storage(n);
        std::vector<const char*> args;
        for (auto& field : storage) {
            if (!std::getline(std::cin, field, '\0')) return 2;
            args.push_back(field.c_str());
        }
        args.push_back(nullptr);
        const int code = refgen_run(n, args.data(), true);
        if (code != 0) return code;
        std::fflush(nullptr);
        while (::write(reply, "1", 1) != 1) {
            if (errno != EINTR) return 2;
        }
    }
}

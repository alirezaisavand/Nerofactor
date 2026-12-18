// Read the native XYZ float channels without RGB/Y-channel conversion.
#include <ImfInputFile.h>
#include <ImfChannelList.h>
#include <ImfFrameBuffer.h>
#include <ImfHeader.h>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected one EXR path");
        Imf::InputFile file(argv[1]);
        const auto window = file.header().dataWindow();
        if (window.min.x != 0 || window.min.y != 0 ||
            window.max.x != 1079 || window.max.y != 1079)
            throw std::runtime_error("unexpected native raster");
        constexpr int width = 1080;
        std::vector<float> values(width * width * 3);
        Imf::FrameBuffer buffer;
        const char* names[] = {"X", "Y", "Z"};
        for (int i = 0; i < 3; ++i) {
            const auto* channel = file.header().channels().findChannel(names[i]);
            if (!channel || channel->type != Imf::FLOAT ||
                channel->xSampling != 1 || channel->ySampling != 1)
                throw std::runtime_error("missing exact XYZ channel");
            buffer.insert(names[i], Imf::Slice(Imf::FLOAT,
                reinterpret_cast<char*>(values.data() + i),
                3 * sizeof(float), width * 3 * sizeof(float)));
        }
        file.setFrameBuffer(buffer);
        file.readPixels(0, width - 1);
        std::cout.write(reinterpret_cast<const char*>(values.data()),
                        values.size() * sizeof(float));
        if (!std::cout) throw std::runtime_error("normal stream failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

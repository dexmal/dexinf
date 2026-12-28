#include <NvInfer.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

class Logger final : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "TensorRT: " << message << '\n';
        }
    }
};

std::vector<char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open engine: " + path);
    }
    const auto size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!stream.read(bytes.data(), size)) {
        throw std::runtime_error("cannot read engine: " + path);
    }
    return bytes;
}

template <typename DataType> const char* data_type_name(DataType type) {
    if constexpr (requires { DataType::kE8M0; }) {
        if (type == DataType::kE8M0) {
            return "e8m0";
        }
    }
    switch (type) {
    case DataType::kFLOAT:
        return "fp32";
    case DataType::kHALF:
        return "fp16";
    case DataType::kINT8:
        return "int8";
    case DataType::kINT32:
        return "int32";
    case DataType::kBOOL:
        return "bool";
    case DataType::kUINT8:
        return "uint8";
    case DataType::kFP8:
        return "fp8";
    case DataType::kBF16:
        return "bf16";
    case DataType::kINT64:
        return "int64";
    case DataType::kINT4:
        return "int4";
    case DataType::kFP4:
        return "fp4";
    default:
        return "unknown";
    }
}

void print_dims(const nvinfer1::Dims& dims) {
    std::cout << '[';
    for (std::int32_t index = 0; index < dims.nbDims; ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << dims.d[index];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: tensorrt_inspect ENGINE\n";
        return 2;
    }
    try {
        Logger logger;
        const auto bytes = read_file(argv[1]);
        std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
        if (!runtime) {
            throw std::runtime_error("createInferRuntime failed");
        }
        std::unique_ptr<nvinfer1::ICudaEngine> engine{
            runtime->deserializeCudaEngine(bytes.data(), bytes.size())};
        if (!engine) {
            throw std::runtime_error("deserializeCudaEngine failed");
        }
        std::cout << "engine=" << argv[1] << '\n';
        std::cout << "io_tensors=" << engine->getNbIOTensors() << '\n';
        std::cout << "device_memory=" << engine->getDeviceMemorySizeV2() << '\n';
        for (std::int32_t index = 0; index < engine->getNbIOTensors(); ++index) {
            const char* name = engine->getIOTensorName(index);
            const auto mode = engine->getTensorIOMode(name);
            std::cout << (mode == nvinfer1::TensorIOMode::kINPUT ? "input" : "output")
                      << " name=" << name
                      << " dtype=" << data_type_name(engine->getTensorDataType(name)) << " shape=";
            print_dims(engine->getTensorShape(name));
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

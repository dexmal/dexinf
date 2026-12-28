#include "dm05_weight_pack.h"

#include <cstdint>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: weight_pack_smoke WEIGHT_PACK\n";
        return 2;
    }
    std::string error;
    auto pack = dm05::WeightPack::Open(argv[1], &error);
    if (pack == nullptr) {
        std::cerr << "cannot open weight pack: " << error << '\n';
        return 1;
    }
    const auto* qkv = pack->Find("language.layers.0.attn.qkv.weight");
    const auto* suffix = pack->Find("action.layers.33.mlp.down.weight");
    if (qkv == nullptr || suffix == nullptr || qkv->shape.size() != 2 || qkv->shape[0] != 2560 ||
        qkv->shape[1] != 4096 || suffix->shape.size() != 2 || suffix->shape[0] != 4096 ||
        suffix->shape[1] != 1024) {
        std::cerr << "required runtime tensor contract is missing\n";
        return 1;
    }
    const auto* first_word = static_cast<const std::uint16_t*>(qkv->data);
    std::cout << "weight pack smoke passed: tensors=" << pack->tensors().size()
              << ", bytes=" << pack->file_bytes() << ", qkv_first_bf16_bits=" << first_word[0]
              << '\n';
    return 0;
}

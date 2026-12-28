#include <cuda.h>

CUresult dm05_prefix_embedding_b576_576x262208x2560x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr);
void load_dm05_prefix_embedding_b576_576x262208x2560x1024_warps8xstages3();
void unload_dm05_prefix_embedding_b576_576x262208x2560x1024_warps8xstages3();

int dm05_prefix_embedding_b576_get_num_algos(void);

CUresult dm05_prefix_embedding_b576_default(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr);
CUresult dm05_prefix_embedding_b576(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_prefix_embedding_b576();
void unload_dm05_prefix_embedding_b576();

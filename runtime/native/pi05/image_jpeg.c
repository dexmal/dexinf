/* Decode with the same libjpeg-turbo ABI and defaults as the pinned Pillow. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <jpeglib.h>

struct pi05_jpeg_error {
  struct jpeg_error_mgr manager;
  jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
  int warnings;
};
struct pi05_jpeg_state {
  struct jpeg_decompress_struct decoder;
  struct pi05_jpeg_error error;
};
static void fail(j_common_ptr common) {
  struct pi05_jpeg_error* error=(struct pi05_jpeg_error*)common->err;
  (*common->err->format_message)(common,error->message);
  longjmp(error->jump,1);
}
static void message(j_common_ptr common,int level) {
  struct pi05_jpeg_error* error=(struct pi05_jpeg_error*)common->err;
  if(level<0){
    error->warnings++;
    (*common->err->format_message)(common,error->message);
  }
}
int pi05_decode_jpeg(const uint8_t* input,size_t bytes,uint8_t* output,size_t elements,
                     char* error,size_t error_capacity) {
  if(error && error_capacity)error[0]='\0';
  if(!input || !bytes || !output || elements!=224*224*3 || !error || !error_capacity)return -1;
  struct pi05_jpeg_state* state=calloc(1,sizeof(*state));
  if(!state){snprintf(error,error_capacity,"JPEG state allocation failed");return -1;}
  state->decoder.err=jpeg_std_error(&state->error.manager);
  state->error.manager.error_exit=fail;
  state->error.manager.emit_message=message;
  if(setjmp(state->error.jump)){
    snprintf(error,error_capacity,"JPEG decode failed: %s",state->error.message);
    if(state->decoder.mem)jpeg_destroy_decompress(&state->decoder);
    free(state);return -1;
  }
  jpeg_create_decompress(&state->decoder);
  jpeg_mem_src(&state->decoder,input,bytes);
  jpeg_read_header(&state->decoder,TRUE);
  if(state->decoder.image_width!=224 || state->decoder.image_height!=224 ||
     state->decoder.num_components!=3 || state->decoder.data_precision!=8 ||
     (state->decoder.jpeg_color_space!=JCS_RGB && state->decoder.jpeg_color_space!=JCS_YCbCr)){
    snprintf(error,error_capacity,"PI0.5 requires original 224x224 RGB8 JPEG");
    jpeg_destroy_decompress(&state->decoder);free(state);return -1;
  }
  state->decoder.out_color_space=JCS_RGB;
  state->decoder.dct_method=JDCT_ISLOW;
  state->decoder.do_fancy_upsampling=TRUE;
  state->decoder.do_block_smoothing=TRUE;
  jpeg_start_decompress(&state->decoder);
  if(state->decoder.output_width!=224 || state->decoder.output_height!=224 || state->decoder.output_components!=3){
    snprintf(error,error_capacity,"PI0.5 JPEG output geometry differs");
    jpeg_destroy_decompress(&state->decoder);free(state);return -1;
  }
  while(state->decoder.output_scanline<224){
    JSAMPROW row=output+state->decoder.output_scanline*224*3;
    if(jpeg_read_scanlines(&state->decoder,&row,1)!=1){
      snprintf(error,error_capacity,"PI0.5 JPEG scanline suspended");
      jpeg_destroy_decompress(&state->decoder);free(state);return -1;
    }
  }
  jpeg_finish_decompress(&state->decoder);
  if(state->error.warnings){
    snprintf(error,error_capacity,"JPEG warning: %s",state->error.message);
    jpeg_destroy_decompress(&state->decoder);free(state);return -1;
  }
  jpeg_destroy_decompress(&state->decoder);free(state);return 0;
}

#include <jni.h>
#include <stddef.h>
#include <stdint.h>

extern int jgpt_tts_conv(int64_t step, int layer, int frames, int width, int dilation,
                         const unsigned char *active, const float *input, const float *weights,
                         const float *bias, const float *upstream, float *output, float *dx, float *dw, float *db);

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_tts_TtsCudaConvolution_convolution(
        JNIEnv *env, jclass type, jlong step, jint layer, jint frames, jint width, jint dilation, jbyteArray active,
        jfloatArray input, jfloatArray weights, jfloatArray bias, jfloatArray upstream,
        jfloatArray output, jfloatArray dx, jfloatArray dw, jfloatArray db) {
    (void)type;
    if (frames < 1 || frames > 8192 || width < 1 || width > 512 || dilation < 1 || dilation > 8 ||
        !active || (*env)->GetArrayLength(env, active) != frames) return -1;

    if (step < 0 || layer < 0 || layer >= 6 || (!output && !upstream) ||
        (!!upstream != !!dx) || (!!upstream != !!dw)) return -1;
    const int cached_backward = step != 0 && !output;
    if (cached_backward ? (input || weights) : (!input || !weights)) return -1;
    if (step != 0 && (output ? (!bias || upstream) : !db)) return -1;
    if ((bias && !output) || (db && !cached_backward)) return -1;

    jfloatArray arrays[] = {input, weights, bias, upstream, output, dx, dw, db};
    jsize matrix = frames * width;
    jsize kernel = 5 * width * width;
    jsize lengths[] = {matrix, kernel, width, matrix, matrix, matrix, kernel, width};
    for (int i = 0; i < 8; i++) {
        if (!arrays[i]) continue;
        if ((*env)->GetArrayLength(env, arrays[i]) != lengths[i]) return -1;
        for (int j = 0; j < i; j++) {
            if ((*env)->IsSameObject(env, arrays[i], arrays[j])) return -1;
        }
    }

    jbyte *mask = (*env)->GetByteArrayElements(env, active, NULL);
    if (!mask) return -2;
    jfloat *pointers[8] = {NULL};
    int acquired = 0;
    for (; acquired < 8; acquired++) {
        if (!arrays[acquired]) continue;
        pointers[acquired] = (*env)->GetFloatArrayElements(env, arrays[acquired], NULL);
        if (!pointers[acquired]) break;
    }
    int status = -2;
    if (acquired == 8) {
        status = jgpt_tts_conv(step, layer, frames, width, dilation, (const unsigned char *)mask,
                              pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[5], pointers[6], pointers[7]);
    }
    for (int i = 0; i < acquired; i++) {
        if (!pointers[i]) continue;
        (*env)->ReleaseFloatArrayElements(env, arrays[i], pointers[i], i >= 4 && !status ? 0 : JNI_ABORT);
    }
    (*env)->ReleaseByteArrayElements(env, active, mask, JNI_ABORT);
    return status;
}

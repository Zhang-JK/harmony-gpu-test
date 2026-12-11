/* Same fixed-point math as cpu.c; one work-item per output pixel, all channels. */

static int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

__kernel void blur_h(__global const uchar *src, __global ushort *tmp, int w, int h, int ch,
                     __global const int *weights, int radius)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h)
        return;
    __global const uchar *row = src + y * w * ch;
    for (int c = 0; c < ch; c++) {
        int acc = 0;
        for (int k = -radius; k <= radius; k++)
            acc += weights[k + radius] * row[clampi(x + k, 0, w - 1) * ch + c];
        tmp[(y * w + x) * ch + c] = (ushort)((acc + (1 << 5)) >> 6);
    }
}

__kernel void blur_v(__global const ushort *tmp, __global uchar *dst, int w, int h, int ch,
                     __global const int *weights, int radius)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h)
        return;
    int stride = w * ch;
    for (int c = 0; c < ch; c++) {
        int acc = 0;
        for (int k = -radius; k <= radius; k++)
            acc += weights[k + radius] * tmp[clampi(y + k, 0, h - 1) * stride + x * ch + c];
        dst[y * stride + x * ch + c] = (uchar)clampi((acc + (1 << 21)) >> 22, 0, 255);
    }
}

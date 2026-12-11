/* global = (row_bytes, frames * rows): one work-item per output byte. */
__kernel void absdiff(__global const uchar *video, __global uchar *diff, int row_bytes, int rows, int frames,
                      long frame_bytes)
{
    int x = (int)get_global_id(0);
    int r = (int)get_global_id(1);
    if (x >= row_bytes || r >= frames * rows)
        return;
    long off = (long)(r / rows) * frame_bytes + (long)(r % rows) * row_bytes + x;
    int a = video[off], b = video[off + frame_bytes];
    diff[off] = (uchar)(a > b ? a - b : b - a);
}

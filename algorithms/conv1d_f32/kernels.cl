__kernel void conv1d(__global const float *x, __global const float *taps, __global float *y, int n, int k)
{
    int i = (int)get_global_id(0);
    if (i >= n)
        return;
    int pad = k / 2;
    float acc = 0.0f;
    for (int t = 0; t < k; t++) {
        int idx = clamp(i + t - pad, 0, n - 1);
        acc += taps[t] * x[idx];
    }
    y[i] = acc;
}

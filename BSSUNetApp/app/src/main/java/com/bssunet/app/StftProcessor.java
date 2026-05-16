package com.bssunet.app;

/**
 * Short-Time Fourier Transform (STFT) and inverse STFT.
 *
 * Matches Python pipeline exactly:
 *   N_FFT=2048, HOP=512, SR=22050, Hann window
 *
 * Returns:
 *   magnitude : float[freqBins][timeFrames]  — linear magnitude
 *   phase     : float[freqBins][timeFrames][2] — [real, imag] of complex unit
 */
public class StftProcessor {

    public static final int N_FFT      = 2048;
    public static final int HOP_LENGTH = 512;
    public static final int FREQ_BINS  = N_FFT / 2 + 1;  // 1025

    private final float[] window;

    public StftProcessor() {
        window = new float[N_FFT];
        for (int i = 0; i < N_FFT; i++) {
            window[i] = (float) (0.5 * (1 - Math.cos(2 * Math.PI * i / (N_FFT - 1))));
        }
    }

    // ── STFT ─────────────────────────────────────────────────────────────────

    public StftResult stft(float[] signal) {
        int nFrames = (signal.length - N_FFT) / HOP_LENGTH + 1;
        if (nFrames <= 0) nFrames = 1;

        float[][] mag     = new float[FREQ_BINS][nFrames];
        float[][][] phase = new float[FREQ_BINS][nFrames][2]; // [re, im] unit

        float[] frame  = new float[N_FFT];
        float[] re     = new float[N_FFT];
        float[] im     = new float[N_FFT];

        for (int t = 0; t < nFrames; t++) {
            int start = t * HOP_LENGTH;
            for (int i = 0; i < N_FFT; i++) {
                int idx = start + i;
                frame[i] = (idx < signal.length) ? signal[idx] * window[i] : 0f;
            }

            fft(frame, re, im);

            for (int f = 0; f < FREQ_BINS; f++) {
                float r = re[f], im_f = im[f];
                float m = (float) Math.sqrt(r * r + im_f * im_f);
                mag[f][t] = m;
                float inv = 1f / (m + 1e-8f);
                phase[f][t][0] = r * inv;   // real part of unit complex
                phase[f][t][1] = im_f * inv;
            }
        }

        return new StftResult(mag, phase, nFrames);
    }

    // ── iSTFT (overlap-add) ───────────────────────────────────────────────────

    public float[] istft(float[][] mag, float[][][] phase, int nFrames) {
        int signalLen = (nFrames - 1) * HOP_LENGTH + N_FFT;
        float[] out   = new float[signalLen];
        float[] norm  = new float[signalLen];

        float[] re = new float[N_FFT];
        float[] im = new float[N_FFT];
        float[] fr = new float[N_FFT];

        for (int t = 0; t < nFrames; t++) {
            // Reconstruct full spectrum (Hermitian symmetric for real signal)
            for (int f = 0; f < FREQ_BINS; f++) {
                re[f] = mag[f][t] * phase[f][t][0];
                im[f] = mag[f][t] * phase[f][t][1];
            }
            for (int f = FREQ_BINS; f < N_FFT; f++) {
                int mirror = N_FFT - f;
                re[f] =  re[mirror];
                im[f] = -im[mirror];
            }

            ifft(re, im, fr);

            int start = t * HOP_LENGTH;
            for (int i = 0; i < N_FFT; i++) {
                out[start + i]  += fr[i] * window[i];
                norm[start + i] += window[i] * window[i];
            }
        }

        // Normalize by window overlap
        for (int i = 0; i < signalLen; i++) {
            if (norm[i] > 1e-8f) out[i] /= norm[i];
        }
        return out;
    }

    // ── Cooley-Tukey FFT (in-place, radix-2, iterative) ─────────────────────

    private void fft(float[] input, float[] outRe, float[] outIm) {
        for (int i = 0; i < N_FFT; i++) { outRe[i] = input[i]; outIm[i] = 0f; }
        fftInPlace(outRe, outIm);
    }

    // Complex in-place FFT used by both fft() and ifft()
    private void fftInPlace(float[] re, float[] im) {
        int n = N_FFT;
        int j = 0;
        for (int i = 1; i < n; i++) {
            int bit = n >> 1;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) {
                float tr = re[i]; re[i] = re[j]; re[j] = tr;
                float ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            double ang = -2 * Math.PI / len;
            float wRe  = (float) Math.cos(ang);
            float wIm  = (float) Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                float curRe = 1f, curIm = 0f;
                for (int k = 0; k < len / 2; k++) {
                    int u = i + k, v = i + k + len / 2;
                    float tr = curRe * re[v] - curIm * im[v];
                    float ti = curRe * im[v] + curIm * re[v];
                    re[v] = re[u] - tr;  im[v] = im[u] - ti;
                    re[u] += tr;         im[u] += ti;
                    float nr = curRe * wRe - curIm * wIm;
                    curIm    = curRe * wIm + curIm * wRe;
                    curRe    = nr;
                }
            }
        }
    }

    // IFFT via conj(FFT(conj(X)))/N — correct complex IFFT
    private void ifft(float[] inRe, float[] inIm, float[] out) {
        float[] re = inRe.clone();
        float[] im = new float[N_FFT];
        for (int i = 0; i < N_FFT; i++) im[i] = -inIm[i]; // conjugate input
        fftInPlace(re, im);                                  // forward FFT
        float scale = 1f / N_FFT;
        for (int i = 0; i < N_FFT; i++) out[i] = re[i] * scale; // real part (Hermitian input → real output)
    }

    // ── Log magnitude helpers ─────────────────────────────────────────────────

    /** log1p(mag) — matches Python np.log1p */
    public static float[][] logMagnitude(float[][] mag) {
        int F = mag.length, T = mag[0].length;
        float[][] lm = new float[F][T];
        for (int f = 0; f < F; f++)
            for (int t = 0; t < T; t++)
                lm[f][t] = (float) Math.log1p(mag[f][t]);
        return lm;
    }

    /** expm1(lm) */
    public static float[][] expMagnitude(float[][] lm) {
        int F = lm.length, T = lm[0].length;
        float[][] mag = new float[F][T];
        for (int f = 0; f < F; f++)
            for (int t = 0; t < T; t++)
                mag[f][t] = (float) Math.expm1(Math.max(0, lm[f][t]));
        return mag;
    }

    /** Min-max normalize, returns [normalized, min, max] */
    public static Object[] normalizeSpectrogram(float[][] spec) {
        float mn = Float.MAX_VALUE, mx = Float.MIN_VALUE;
        for (float[] row : spec)
            for (float v : row) { if (v < mn) mn = v; if (v > mx) mx = v; }

        float range     = mx - mn + 1e-8f;
        int F = spec.length, T = spec[0].length;
        float[][] norm  = new float[F][T];
        for (int f = 0; f < F; f++)
            for (int t = 0; t < T; t++)
                norm[f][t] = (spec[f][t] - mn) / range;

        return new Object[]{norm, mn, mx};
    }

    // ── Result container ──────────────────────────────────────────────────────

    public static class StftResult {
        public final float[][] mag;
        public final float[][][] phase;
        public final int nFrames;
        StftResult(float[][] mag, float[][][] phase, int nFrames) {
            this.mag = mag; this.phase = phase; this.nFrames = nFrames;
        }
    }
}

package com.bssunet.app;

import android.content.Context;
import ai.onnxruntime.*;

import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.*;

/**
 * BSS U-Net inference via ONNX Runtime.
 *
 * Pipeline matches inference.py exactly:
 *   wav → resample 22050 → chunks (10 s)
 *   chunk → STFT → log1p(mag) → min-max normalize → model → mask
 *   → Wiener filter on mask
 *   → mw * linear_mag → iSTFT with original phase
 */
public class BSSInferenceEngine implements AutoCloseable {

    private static final int SAMPLE_RATE   = 22050;
    private static final int CHUNK_SAMPLES = SAMPLE_RATE * 10;

    // Model exported with input_shape=(1,1,1024,256) — freq dim FIXED at 1024
    private static final int F_MODEL = 1024;
    private static final int F_STFT  = StftProcessor.FREQ_BINS; // 1025

    private final OrtEnvironment env;
    private final OrtSession session;
    private final StftProcessor stft;

    public interface ProgressCallback {
        void onProgress(int percent, String message);
    }

    public BSSInferenceEngine(Context ctx) throws OrtException {
        env  = OrtEnvironment.getEnvironment();
        stft = new StftProcessor();

        byte[] modelBytes = loadModelFromAssets(ctx);
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);
        session = env.createSession(modelBytes, opts);
    }

    private byte[] loadModelFromAssets(Context ctx) {
        try (InputStream is = ctx.getAssets().open("bss_unet.onnx")) {
            byte[] data = new byte[is.available()];
            is.read(data);
            return data;
        } catch (Exception e) {
            throw new RuntimeException("Cannot load bss_unet.onnx from assets: " + e.getMessage(), e);
        }
    }

    public static class SeparationResult {
        public final float[] vocals;
        public final float[] accompaniment;
        public SeparationResult(float[] v, float[] a) { vocals = v; accompaniment = a; }
    }

    public SeparationResult separate(float[] rawSamples, int srcRate,
                                     ProgressCallback cb) throws OrtException {

        cb.onProgress(5, "Resampling...");
        float[] mono   = AudioUtils.toMono(rawSamples, 1);
        float[] signal = AudioUtils.resample(mono, srcRate, SAMPLE_RATE);

        int totalChunks = (int) Math.ceil((double) signal.length / CHUNK_SAMPLES);
        float[] vocals  = new float[signal.length];
        float[] accomp  = new float[signal.length];

        for (int ci = 0; ci < totalChunks; ci++) {
            int start = ci * CHUNK_SAMPLES;
            int end   = Math.min(start + CHUNK_SAMPLES, signal.length);
            float[] chunk = Arrays.copyOfRange(signal, start, end);

            int pct = 5 + (int)((ci * 90.0) / totalChunks);
            cb.onProgress(pct, "Chunk " + (ci + 1) + "/" + totalChunks + "...");

            // 1. STFT → linear mag [1025][T], unit-complex phase [1025][T][2]
            StftProcessor.StftResult r = stft.stft(chunk);
            float[][] mag   = r.mag;
            float[][][] ph  = r.phase;
            int T           = r.nFrames;

            // 2. log1p(mag) for model input only
            float[][] logMag = StftProcessor.logMagnitude(mag);

            // 3. Min-max normalize log-mag
            Object[] normResult = StftProcessor.normalizeSpectrogram(logMag);
            float[][] norm = (float[][]) normResult[0];  // [1025][T]

            // 4. Build model input: crop to 1024 bins, pad time (min 64 for bottleneck)
            int Tpad  = Math.max(64, nextMultiple(T, 32));
            float[] input = new float[F_MODEL * Tpad];
            for (int f = 0; f < F_MODEL; f++)
                for (int t = 0; t < T; t++)
                    input[f * Tpad + t] = norm[f][t];

            // 5. Run model → mask [1,1,1024,Tpad]
            long[] shape = {1, 1, F_MODEL, Tpad};
            OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape);
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("mixture_spectrogram", tensor);

            OrtSession.Result res = session.run(inputs);
            float[][][][] maskArr = (float[][][][]) res.get(0).getValue();
            tensor.close();
            res.close();

            // 6. Wiener soft mask applied to LINEAR magnitude (matches inference.py)
            //    mw = m^2 / (m^2 + (1-m)^2 + eps)
            //    vocal  = mw * linear_mag
            //    accomp = (1 - mw) * linear_mag
            int maskT = maskArr[0][0][0].length; // may be slightly < Tpad after UNet crop
            int useT  = Math.min(T, maskT);

            float[][] vocalLinMag  = new float[F_STFT][T];
            float[][] accompLinMag = new float[F_STFT][T];

            for (int f = 0; f < F_MODEL; f++) {
                for (int t = 0; t < useT; t++) {
                    float m  = maskArr[0][0][f][t];
                    float mw = (m * m) / (m * m + (1f - m) * (1f - m) + 1e-8f);
                    vocalLinMag[f][t]  = mw * mag[f][t];
                    accompLinMag[f][t] = (1f - mw) * mag[f][t];
                }
            }
            // bin 1024 (Nyquist) and any clipped time frames remain 0

            // 7. iSTFT with original phase
            float[] vocalChunk  = stft.istft(vocalLinMag,  ph, T);
            float[] accompChunk = stft.istft(accompLinMag, ph, T);

            int copyLen = end - start;
            for (int i = 0; i < copyLen && i < vocalChunk.length; i++) {
                vocals[start + i] = vocalChunk[i];
                accomp[start + i] = accompChunk[i];
            }
        }

        cb.onProgress(100, "Done!");
        return new SeparationResult(vocals, accomp);
    }

    private static int nextMultiple(int n, int mult) {
        return (n + mult - 1) / mult * mult;
    }

    @Override
    public void close() {
        try { session.close(); } catch (OrtException ignored) {}
        env.close();
    }
}

package com.bssunet.app;

import android.content.Context;
import android.media.*;
import android.net.Uri;

import java.io.*;
import java.nio.*;
import java.util.*;

public class AudioUtils {

    public static class WavInfo {
        public float[] samples;
        public int sampleRate;
        public int channels;
        public int totalSamples;
    }

    // ── Decode any audio format (MP3, AAC, WAV, OGG…) via MediaCodec ─────────

    public static WavInfo decodeAudio(Context ctx, Uri uri) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(ctx, uri, null);

            int audioTrack = -1;
            MediaFormat format = null;
            for (int i = 0; i < extractor.getTrackCount(); i++) {
                MediaFormat f = extractor.getTrackFormat(i);
                if (f.getString(MediaFormat.KEY_MIME).startsWith("audio/")) {
                    audioTrack = i;
                    format = f;
                    break;
                }
            }
            if (audioTrack < 0) throw new IOException("No audio track found in file");

            extractor.selectTrack(audioTrack);
            String mime     = format.getString(MediaFormat.KEY_MIME);
            int sampleRate  = format.getInteger(MediaFormat.KEY_SAMPLE_RATE);
            int channels    = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT);

            MediaCodec codec = MediaCodec.createDecoderByType(mime);
            codec.configure(format, null, null, 0);
            codec.start();

            List<short[]> chunks = new ArrayList<>();
            int totalShorts = 0;
            boolean eos = false;
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();

            while (!eos) {
                // Feed input
                int inIdx = codec.dequeueInputBuffer(10_000);
                if (inIdx >= 0) {
                    ByteBuffer inBuf = codec.getInputBuffer(inIdx);
                    inBuf.clear();
                    int size = extractor.readSampleData(inBuf, 0);
                    if (size < 0) {
                        codec.queueInputBuffer(inIdx, 0, 0, 0,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        eos = true;
                    } else {
                        codec.queueInputBuffer(inIdx, 0, size,
                                extractor.getSampleTime(), 0);
                        extractor.advance();
                    }
                }

                // Drain output
                int outIdx = codec.dequeueOutputBuffer(info, 10_000);
                if (outIdx >= 0) {
                    ByteBuffer outBuf = codec.getOutputBuffer(outIdx);
                    if (outBuf != null && info.size > 0) {
                        outBuf.position(info.offset);
                        outBuf.limit(info.offset + info.size);
                        ShortBuffer sb = outBuf.order(ByteOrder.nativeOrder()).asShortBuffer();
                        short[] arr = new short[sb.remaining()];
                        sb.get(arr);
                        chunks.add(arr);
                        totalShorts += arr.length;
                    }
                    codec.releaseOutputBuffer(outIdx, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) eos = true;
                }
            }

            codec.stop();
            codec.release();

            // Flatten chunks → float[]
            float[] samples = new float[totalShorts];
            int pos = 0;
            for (short[] c : chunks) {
                for (short s : c) samples[pos++] = s / 32768f;
            }

            WavInfo result       = new WavInfo();
            result.samples       = samples;
            result.sampleRate    = sampleRate;
            result.channels      = channels;
            result.totalSamples  = totalShorts / channels;
            return result;

        } finally {
            extractor.release();
        }
    }

    // ── Read PCM WAV (fallback) ───────────────────────────────────────────────

    public static WavInfo readWav(File file) throws IOException {
        try (FileInputStream fis = new FileInputStream(file);
             DataInputStream dis = new DataInputStream(new BufferedInputStream(fis))) {

            readString(dis, 4); // RIFF
            readInt32LE(dis);   // chunk size
            readString(dis, 4); // WAVE

            readString(dis, 4); // fmt
            int fmtSize      = readInt32LE(dis);
            readInt16LE(dis);   // audio format (PCM=1)
            int channels     = readInt16LE(dis);
            int sampleRate   = readInt32LE(dis);
            readInt32LE(dis);   // byte rate
            readInt16LE(dis);   // block align
            int bitsPerSample = readInt16LE(dis);
            if (fmtSize > 16) dis.skipBytes(fmtSize - 16);

            String chunkId;
            int dataSize;
            while (true) {
                chunkId  = readString(dis, 4);
                dataSize = readInt32LE(dis);
                if (chunkId.equals("data")) break;
                dis.skipBytes(dataSize);
            }

            int numSamples = dataSize / (bitsPerSample / 8);
            float[] samples = new float[numSamples];
            float scale = 1.0f / 32768.0f;
            for (int i = 0; i < numSamples; i++) {
                samples[i] = (short) readInt16LE(dis) * scale;
            }

            WavInfo info      = new WavInfo();
            info.samples      = samples;
            info.sampleRate   = sampleRate;
            info.channels     = channels;
            info.totalSamples = numSamples / channels;
            return info;
        }
    }

    // ── Write PCM WAV ─────────────────────────────────────────────────────────

    public static void writeWav(File file, float[] samples, int sampleRate, int channels)
            throws IOException {
        int dataSize  = samples.length * 2;
        int totalSize = 44 + dataSize - 8;

        try (FileOutputStream fos = new FileOutputStream(file);
             DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(fos))) {
            dos.writeBytes("RIFF");
            writeInt32LE(dos, totalSize);
            dos.writeBytes("WAVE");
            dos.writeBytes("fmt ");
            writeInt32LE(dos, 16);
            writeInt16LE(dos, 1);
            writeInt16LE(dos, channels);
            writeInt32LE(dos, sampleRate);
            writeInt32LE(dos, sampleRate * channels * 2);
            writeInt16LE(dos, channels * 2);
            writeInt16LE(dos, 16);
            dos.writeBytes("data");
            writeInt32LE(dos, dataSize);
            for (float s : samples) {
                writeInt16LE(dos, (short) Math.max(-32768, Math.min(32767, (int)(s * 32767))));
            }
        }
    }

    // ── Mix stereo → mono ─────────────────────────────────────────────────────

    public static float[] toMono(float[] interleaved, int channels) {
        if (channels == 1) return interleaved;
        int n = interleaved.length / channels;
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            float sum = 0;
            for (int c = 0; c < channels; c++) sum += interleaved[i * channels + c];
            out[i] = sum / channels;
        }
        return out;
    }

    // ── Resample (linear interpolation) ──────────────────────────────────────

    public static float[] resample(float[] src, int srcRate, int dstRate) {
        if (srcRate == dstRate) return src;
        double ratio = (double) srcRate / dstRate;
        int n = (int) (src.length / ratio);
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            double pos = i * ratio;
            int lo = (int) pos;
            int hi = Math.min(lo + 1, src.length - 1);
            float frac = (float)(pos - lo);
            out[i] = src[lo] * (1 - frac) + src[hi] * frac;
        }
        return out;
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static String readString(DataInputStream dis, int len) throws IOException {
        byte[] b = new byte[len]; dis.readFully(b); return new String(b);
    }
    private static int readInt32LE(DataInputStream dis) throws IOException {
        int b0=dis.read(),b1=dis.read(),b2=dis.read(),b3=dis.read();
        return b0|(b1<<8)|(b2<<16)|(b3<<24);
    }
    private static int readInt16LE(DataInputStream dis) throws IOException {
        int b0=dis.read(),b1=dis.read(); return (short)(b0|(b1<<8));
    }
    private static void writeInt32LE(DataOutputStream dos, int v) throws IOException {
        dos.write(v&0xFF); dos.write((v>>8)&0xFF); dos.write((v>>16)&0xFF); dos.write((v>>24)&0xFF);
    }
    private static void writeInt16LE(DataOutputStream dos, int v) throws IOException {
        dos.write(v&0xFF); dos.write((v>>8)&0xFF);
    }
}

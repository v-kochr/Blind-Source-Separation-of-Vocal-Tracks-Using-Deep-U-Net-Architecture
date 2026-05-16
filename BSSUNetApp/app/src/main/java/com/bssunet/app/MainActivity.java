package com.bssunet.app;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.view.View;
import android.widget.*;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.cardview.widget.CardView;
import androidx.core.content.ContextCompat;
import androidx.core.content.FileProvider;

import com.google.android.material.button.MaterialButton;

import java.io.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    // UI
    private TextView   tvFileName, tvFileDuration, tvStatus, tvProgressPct, tvOutputPath;
    private MaterialButton btnPickFile, btnSeparate, btnPlayVocals, btnPlayAccomp, btnShare;
    private ProgressBar progressBar;
    private LinearLayout layoutProgress;
    private CardView cardResult;

    // State
    private Uri        selectedUri;
    private File       outputVocals, outputAccomp;
    private MediaPlayer mediaPlayer;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        bindViews();
        requestPermissions();

        btnPickFile.setOnClickListener(v -> pickFileLauncher.launch("audio/*"));
        btnSeparate.setOnClickListener(v -> startSeparation());
        btnPlayVocals.setOnClickListener(v -> playFile(outputVocals));
        btnPlayAccomp.setOnClickListener(v -> playFile(outputAccomp));
        btnShare.setOnClickListener(v -> shareResults());
    }

    private void bindViews() {
        tvFileName     = findViewById(R.id.tvFileName);
        tvFileDuration = findViewById(R.id.tvFileDuration);
        tvStatus       = findViewById(R.id.tvStatus);
        tvProgressPct  = findViewById(R.id.tvProgressPct);
        tvOutputPath   = findViewById(R.id.tvOutputPath);
        btnPickFile    = findViewById(R.id.btnPickFile);
        btnSeparate    = findViewById(R.id.btnSeparate);
        btnPlayVocals  = findViewById(R.id.btnPlayVocals);
        btnPlayAccomp  = findViewById(R.id.btnPlayAccomp);
        btnShare       = findViewById(R.id.btnShare);
        progressBar    = findViewById(R.id.progressBar);
        layoutProgress = findViewById(R.id.layoutProgress);
        cardResult     = findViewById(R.id.cardResult);
    }

    // ── File picker ───────────────────────────────────────────────────────────

    private final ActivityResultLauncher<String> pickFileLauncher =
        registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
            if (uri == null) return;
            selectedUri = uri;
            String name = getFileNameFromUri(uri);
            tvFileName.setText(name);
            tvFileDuration.setText("File selected — tap Separate Vocals");
            btnSeparate.setEnabled(true);
            cardResult.setVisibility(View.GONE);
        });

    // ── Separation ────────────────────────────────────────────────────────────

    private void startSeparation() {
        if (selectedUri == null) return;

        btnSeparate.setEnabled(false);
        btnPickFile.setEnabled(false);
        layoutProgress.setVisibility(View.VISIBLE);
        cardResult.setVisibility(View.GONE);
        setProgress(0, "Loading audio...");

        executor.execute(() -> {
            try {
                // Decode any audio format (MP3, AAC, WAV, OGG…) directly from URI
                AudioUtils.WavInfo wav = AudioUtils.decodeAudio(this, selectedUri);
                float[] mono = AudioUtils.toMono(wav.samples, wav.channels);

                // Run inference
                try (BSSInferenceEngine engine = new BSSInferenceEngine(this)) {
                    BSSInferenceEngine.SeparationResult result = engine.separate(
                        mono, wav.sampleRate,
                        (pct, msg) -> runOnUiThread(() -> setProgress(pct, msg))
                    );

                    // Save outputs
                    File outDir = new File(
                        getExternalFilesDir(Environment.DIRECTORY_MUSIC),
                        "BSS_UNet"
                    );
                    if (!outDir.exists()) outDir.mkdirs();

                    String base = getBaseNameFromUri(selectedUri);
                    outputVocals = new File(outDir, base + "_vocals.wav");
                    outputAccomp = new File(outDir, base + "_accompaniment.wav");

                    AudioUtils.writeWav(outputVocals, result.vocals, 22050, 1);
                    AudioUtils.writeWav(outputAccomp, result.accompaniment, 22050, 1);

                    runOnUiThread(() -> showResult(outDir));
                }

            } catch (Exception e) {
                String msg = e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName();
                runOnUiThread(() -> showError(msg));
            }
        });
    }

    private void setProgress(int pct, String msg) {
        progressBar.setProgress(pct);
        tvProgressPct.setText(pct + "%");
        tvStatus.setText(msg);
    }

    private void showResult(File outDir) {
        layoutProgress.setVisibility(View.GONE);
        cardResult.setVisibility(View.VISIBLE);
        btnSeparate.setEnabled(true);
        btnPickFile.setEnabled(true);
        tvOutputPath.setText("Saved to: " + outDir.getAbsolutePath());
    }

    private void showError(String msg) {
        layoutProgress.setVisibility(View.GONE);
        btnSeparate.setEnabled(true);
        btnPickFile.setEnabled(true);
        Toast.makeText(this, "Error: " + msg, Toast.LENGTH_LONG).show();
    }

    // ── Playback ──────────────────────────────────────────────────────────────

    private void playFile(File f) {
        if (f == null || !f.exists()) {
            Toast.makeText(this, "File not found", Toast.LENGTH_SHORT).show();
            return;
        }
        if (mediaPlayer != null) {
            mediaPlayer.stop();
            mediaPlayer.release();
        }
        mediaPlayer = new MediaPlayer();
        try {
            FileInputStream fis = new FileInputStream(f);
            mediaPlayer.setDataSource(fis.getFD());
            fis.close();
            mediaPlayer.prepare();
            mediaPlayer.start();
            Toast.makeText(this, "Playing " + f.getName(), Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Toast.makeText(this, "Playback error: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    // ── Share ─────────────────────────────────────────────────────────────────

    private void shareResults() {
        if (outputVocals == null || outputAccomp == null) return;

        Uri uriV = FileProvider.getUriForFile(this,
                getPackageName() + ".provider", outputVocals);
        Uri uriA = FileProvider.getUriForFile(this,
                getPackageName() + ".provider", outputAccomp);

        Intent share = new Intent(Intent.ACTION_SEND_MULTIPLE);
        share.setType("audio/wav");
        java.util.ArrayList<Uri> uris = new java.util.ArrayList<>();
        uris.add(uriV);
        uris.add(uriA);
        share.putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris);
        share.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivity(Intent.createChooser(share, "Share separated tracks"));
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private void copyUriToFile(Uri uri, File dest) throws IOException {
        try (InputStream in  = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(dest)) {
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
        }
    }

    private String getFileNameFromUri(Uri uri) {
        String path = uri.getLastPathSegment();
        return (path != null) ? path : uri.toString();
    }

    private String getBaseNameFromUri(Uri uri) {
        String name = getFileNameFromUri(uri);
        int dot = name.lastIndexOf('.');
        return (dot > 0) ? name.substring(0, dot) : name;
    }

    private void requestPermissions() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this,
                    Manifest.permission.READ_MEDIA_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{Manifest.permission.READ_MEDIA_AUDIO}, 1);
            }
        } else {
            if (ContextCompat.checkSelfPermission(this,
                    Manifest.permission.READ_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{
                    Manifest.permission.READ_EXTERNAL_STORAGE,
                    Manifest.permission.WRITE_EXTERNAL_STORAGE}, 1);
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (mediaPlayer != null) { mediaPlayer.release(); mediaPlayer = null; }
        executor.shutdown();
    }
}

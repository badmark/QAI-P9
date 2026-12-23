package com.qpixelai.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.Settings;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.view.animation.DecelerateInterpolator;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * QAI — Minimalist OLED AI Companion Interface.
 * Displays expressive animated eyes that smoothly morph into a flowing thinking wave
 * when processing a model call, with zero emojis and custom vector icons throughout.
 * All settings, model controls, tools, image generation, API bridge, exports, and
 * Wear OS installer live inside a clean slide-out side menu drawer.
 */
public class MainActivity extends Activity {
    public static final String EXTRA_LAUNCH_VOICE_ASSIST = "com.qpixelai.app.VOICE_ASSIST";
    private static final int REQ_AUDIO_PERM = 2001;
    private static final int REQ_PICK_IMAGE = 2002;

    /* Device identity constants (customized per fork: QAI-P11 vs QAI-P9 vs QAI-S25) */
    private static final String APP_BRAND    = "QAI-P9";
    private static final String DEVICE_SHORT = "Pixel 9 Pro · Tensor G4";
    private static final String DEVICE_FULL  = "Pixel 9 Pro (Tensor G4)";

    private final Qwen4Runtime runtime = new Qwen4Runtime();
    private final ImageGenRuntime imageRuntime = new ImageGenRuntime();
    private OpenAiServer apiServer;
    private QaiClusterManager clusterManager;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService imageExecutor = Executors.newSingleThreadExecutor();

    private final List<Integer> conversationTokens = new ArrayList<>();
    private final List<ChatExporter.ChatTurn> chatHistory = new ArrayList<>();
    private boolean hasSystemPrompt = false;
    private volatile boolean generating = false;
    private volatile boolean loadingModel = false;
    private volatile boolean downloadingModel = false;
    private final AtomicBoolean downloadCancelFlag = new AtomicBoolean(false);

    /* Preferences */
    private boolean autoLoadModel = true;      /* Default ON per user request */
    private boolean launchAtStartup = false;
    private String selectedImageModelKey = ImageGenRuntime.MODEL_KEY_SDXS;
    private String imageSaveDir = ImageGenRuntime.OUTPUT_GALLERY_DIR;
    private String exportSaveDir = ChatExporter.DEFAULT_EXPORT_DIR;
    private int savedApiPort = 8080;
    private String savedApiKey = "";

    /* Voice: STT + TTS */
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean ttsAutoSpeak = true;
    private SpeechRecognizer speechRecognizer;
    private boolean listening = false;
    private boolean pendingVoiceAssist = false;

    /* Main Screen Views */
    private View statusDot;
    private TextView headerStatusText;
    private QaiIconView speakerIcon;
    private QaiFaceView faceView;
    private TextView faceCaption;
    private TextView faceMeta;
    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private boolean chatLogVisible = false;
    private LinearLayout attachPreviewBar;
    private ImageView attachThumb;
    private TextView attachLabel;
    private File pendingImageFile = null;
    private FrameLayout btnMicWrap;
    private QaiIconView micIcon;
    private EditText promptInput;
    private FrameLayout btnSendWrap;
    private QaiIconView sendIcon;

    /* Side Drawer Views */
    private FrameLayout drawerOverlay;
    private View drawerScrim;
    private LinearLayout drawerPanel;
    private boolean drawerOpen = false;
    private int drawerWidthPx = 0;

    private TextView drawerModelStatus;
    private ProgressBar drawerRamBar;
    private TextView drawerModelActionLabel;
    private TextView drawerChatToggleLabel;
    private TextView drawerApiSubtitle;
    private TextView drawerImgSubtitle;
    private TextView drawerVoiceSubtitle;
    private TextView drawerClusterSubtitle;
    private Switch swAutoLoad;
    private Switch swBootLaunch;
    private Switch swTts;

    /* Live references inside Image Generation dialog (if open) */
    private TextView dlgImgStatus;
    private ProgressBar dlgDlBar;
    private Button dlgDlBtn;
    private Button dlgSelSdxs;
    private Button dlgSelTurbo;

    /* Live references inside Device Cluster dialog (if open) */
    private TextView dlgClusterPool;
    private LinearLayout dlgClusterSpread;
    private TextView dlgClusterPeerHdr;
    private LinearLayout dlgClusterPeersList;
    private AlertDialog dlgCluster;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        SharedPreferences prefs = getSharedPreferences("qai_prefs", MODE_PRIVATE);
        autoLoadModel = prefs.getBoolean("auto_load_model", true);
        launchAtStartup = prefs.getBoolean("launch_at_startup", false);
        ttsAutoSpeak = prefs.getBoolean("tts_auto_speak", true);
        selectedImageModelKey = prefs.getString("selected_image_model", ImageGenRuntime.MODEL_KEY_SDXS);
        imageSaveDir = prefs.getString("image_save_dir", ImageGenRuntime.OUTPUT_GALLERY_DIR);
        exportSaveDir = prefs.getString("export_save_dir", ChatExporter.DEFAULT_EXPORT_DIR);
        savedApiPort = prefs.getInt("api_port", 8080);
        savedApiKey = prefs.getString("api_key", "");

        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        imageRuntime.setOutputDirPath(imageSaveDir);
        apiServer = new OpenAiServer(getApplicationContext(), runtime, imageRuntime, DEVICE_FULL);
        clusterManager = new QaiClusterManager(getApplicationContext(), DEVICE_FULL);
        clusterManager.setLocalPort(savedApiPort);
        apiServer.setClusterNodeId(clusterManager.getLocalNodeId());
        clusterManager.setListener(() -> runOnUiThread(() -> {
            if (apiServer != null) {
                apiServer.setClusterMeta(clusterManager.getLocalRole(), clusterManager.getPeers().size());
            }
            refreshDrawerState();
            refreshClusterDialogUi();
        }));
        clusterManager.refreshAllPeersAsync();

        Window w = getWindow();
        w.setStatusBarColor(QaiTheme.BG_ABYSS);
        w.setNavigationBarColor(QaiTheme.BG_ABYSS);

        initTts();
        buildRootUi();
        refreshAllState();
        handleAssistIntent(getIntent());

        /* Auto-load Qwen4-35B-A3B on app startup when enabled (default ON) */
        if (autoLoadModel && !runtime.isReady() && !loadingModel
                && hasAllFilesAccess()
                && Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).ready) {
            faceView.postDelayed(this::startQwen4Engine, 250);
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleAssistIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshAllState();
    }

    @Override
    public void onBackPressed() {
        if (drawerOpen) {
            closeDrawer();
            return;
        }
        super.onBackPressed();
    }

    private void handleAssistIntent(Intent intent) {
        if (intent == null) return;
        String action = intent.getAction();
        boolean isAssist = intent.getBooleanExtra(EXTRA_LAUNCH_VOICE_ASSIST, false)
                || Intent.ACTION_ASSIST.equals(action)
                || Intent.ACTION_VOICE_COMMAND.equals(action);
        if (isAssist) {
            intent.removeExtra(EXTRA_LAUNCH_VOICE_ASSIST);
            ttsAutoSpeak = true;
            updateSpeakerUi();
            if (!runtime.isReady() && !loadingModel && hasAllFilesAccess()
                    && Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).ready) {
                startQwen4Engine();
            }
            faceView.postDelayed(this::startListening, 300);
        }
    }

    /* ==================== TTS ENGINE ==================== */

    private void initTts() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                QaiVoiceManager.applyTo(tts, getSharedPreferences("qai_prefs", MODE_PRIVATE));
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override public void onStart(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !generating && !listening) {
                                faceView.setState(QaiFaceView.STATE_SPEAKING);
                            }
                        });
                    }
                    @Override public void onDone(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !generating && !listening && !loadingModel) {
                                faceView.setState(QaiFaceView.STATE_IDLE);
                            }
                        });
                    }
                    @Override public void onError(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !generating && !listening && !loadingModel) {
                                faceView.setState(QaiFaceView.STATE_IDLE);
                            }
                        });
                    }
                });
                ttsReady = true;
            }
        });
    }

    private void speakText(String text) {
        if (!ttsAutoSpeak || !ttsReady || tts == null || text == null || text.trim().isEmpty()) return;
        String clean = text.replaceAll("<tool_call>.*?</tool_call>", "")
                .replaceAll("[*`#_~]", " ").trim();
        if (clean.isEmpty()) return;
        if (clean.length() > 1500) clean = clean.substring(0, 1500);
        tts.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "qai_reply");
    }

    private void stopSpeaking() {
        if (tts != null && ttsReady) tts.stop();
        if (faceView != null && !listening && !generating && !loadingModel) {
            faceView.setState(QaiFaceView.STATE_IDLE);
        }
    }

    /* ==================== ROOT UI: SIMPLIFIED EYES + SIDE DRAWER ==================== */

    private void buildRootUi() {
        FrameLayout outerRoot = new FrameLayout(this);
        outerRoot.setBackgroundColor(QaiTheme.BG_ABYSS);

        outerRoot.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sys = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
            }
            return insets;
        });

        /* Main simplified column */
        LinearLayout main = new LinearLayout(this);
        main.setOrientation(LinearLayout.VERTICAL);
        main.setBackgroundColor(QaiTheme.BG_ABYSS);

        /* Minimal Top Bar */
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(12), dp(10), dp(12), dp(8));

        FrameLayout menuBtn = makeIconButton(QaiIconView.Icon.MENU, QaiTheme.TEXT_PRIMARY, 42, 0);
        menuBtn.setOnClickListener(v -> toggleDrawer());
        topBar.addView(menuBtn);

        LinearLayout titleWrap = new LinearLayout(this);
        titleWrap.setOrientation(LinearLayout.VERTICAL);
        titleWrap.setGravity(Gravity.CENTER_HORIZONTAL);

        TextView brand = new TextView(this);
        brand.setText(APP_BRAND);
        brand.setTextColor(QaiTheme.TEXT_PRIMARY);
        brand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        brand.setTypeface(Typeface.DEFAULT_BOLD);
        brand.setLetterSpacing(0.08f);
        titleWrap.addView(brand);

        LinearLayout statusRow = new LinearLayout(this);
        statusRow.setOrientation(LinearLayout.HORIZONTAL);
        statusRow.setGravity(Gravity.CENTER_VERTICAL);
        statusRow.setPadding(0, dp(2), 0, 0);

        statusDot = new View(this);
        LinearLayout.LayoutParams dotLp = new LinearLayout.LayoutParams(dp(6), dp(6));
        dotLp.rightMargin = dp(5);
        statusRow.addView(statusDot, dotLp);

        headerStatusText = new TextView(this);
        headerStatusText.setText("Offline");
        headerStatusText.setTextColor(QaiTheme.TEXT_DIM);
        headerStatusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        statusRow.addView(headerStatusText);
        titleWrap.addView(statusRow);

        topBar.addView(titleWrap, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        FrameLayout spkBtn = new FrameLayout(this);
        speakerIcon = new QaiIconView(this, ttsAutoSpeak ? QaiIconView.Icon.SPEAKER_ON : QaiIconView.Icon.SPEAKER_OFF,
                ttsAutoSpeak ? QaiTheme.CYAN : QaiTheme.TEXT_DIM);
        FrameLayout.LayoutParams spkLp = new FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER);
        spkBtn.addView(speakerIcon, spkLp);
        spkBtn.setOnClickListener(v -> {
            ttsAutoSpeak = !ttsAutoSpeak;
            getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                    .putBoolean("tts_auto_speak", ttsAutoSpeak).apply();
            if (!ttsAutoSpeak) stopSpeaking();
            updateSpeakerUi();
        });
        topBar.addView(spkBtn, new LinearLayout.LayoutParams(dp(40), dp(40)));

        FrameLayout newBtn = makeIconButton(QaiIconView.Icon.PLUS, QaiTheme.TEXT_SECOND, 40, 0);
        newBtn.setOnClickListener(v -> resetConversation());
        topBar.addView(newBtn);

        main.addView(topBar);

        /* Center Stage: Cute Eyes / Thinking Wave + minimal caption + optional chat log */
        LinearLayout stage = new LinearLayout(this);
        stage.setOrientation(LinearLayout.VERTICAL);
        stage.setGravity(Gravity.CENTER_HORIZONTAL);
        stage.setPadding(dp(20), dp(4), dp(20), dp(4));

        faceView = new QaiFaceView(this);
        faceView.setOnClickListener(v -> toggleVoiceInput());
        LinearLayout.LayoutParams faceLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        stage.addView(faceView, faceLp);

        faceCaption = new TextView(this);
        faceCaption.setText("Tap eyes to speak");
        faceCaption.setTextColor(QaiTheme.TEXT_SECOND);
        faceCaption.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        faceCaption.setGravity(Gravity.CENTER);
        faceCaption.setLineSpacing(dp(4), 1f);
        faceCaption.setMaxLines(8);
        faceCaption.setPadding(dp(10), dp(6), dp(10), dp(4));
        faceCaption.setOnClickListener(v -> {
            if (!chatHistory.isEmpty()) setChatLogVisible(!chatLogVisible);
        });
        stage.addView(faceCaption, matchWrap());

        faceMeta = new TextView(this);
        faceMeta.setText("");
        faceMeta.setTextColor(QaiTheme.TEXT_DIM);
        faceMeta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        faceMeta.setGravity(Gravity.CENTER);
        faceMeta.setPadding(0, 0, 0, dp(10));
        stage.addView(faceMeta, matchWrap());

        chatScroll = new ScrollView(this);
        chatScroll.setVisibility(View.GONE);
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(0, dp(4), 0, dp(8));
        chatScroll.addView(chatContainer);
        stage.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.35f));

        main.addView(stage, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        /* Minimal Floating Pill Composer */
        LinearLayout composerWrap = new LinearLayout(this);
        composerWrap.setOrientation(LinearLayout.VERTICAL);
        composerWrap.setPadding(dp(14), dp(6), dp(14), dp(14));

        attachPreviewBar = new LinearLayout(this);
        attachPreviewBar.setOrientation(LinearLayout.HORIZONTAL);
        attachPreviewBar.setGravity(Gravity.CENTER_VERTICAL);
        attachPreviewBar.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.CYAN, 14));
        attachPreviewBar.setPadding(dp(8), dp(6), dp(8), dp(6));
        attachPreviewBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams apLp = matchWrap();
        apLp.bottomMargin = dp(8);

        attachThumb = new ImageView(this);
        attachThumb.setScaleType(ImageView.ScaleType.CENTER_CROP);
        LinearLayout.LayoutParams thLp = new LinearLayout.LayoutParams(dp(40), dp(40));
        thLp.rightMargin = dp(10);
        attachPreviewBar.addView(attachThumb, thLp);

        attachLabel = new TextView(this);
        attachLabel.setText("Photo attached");
        attachLabel.setTextColor(QaiTheme.TEXT_SECOND);
        attachLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        attachPreviewBar.addView(attachLabel, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        FrameLayout clearImgBtn = makeIconButton(QaiIconView.Icon.CLOSE, QaiTheme.TEXT_MUTED, 32, 0);
        clearImgBtn.setOnClickListener(v -> clearAttachedImage());
        attachPreviewBar.addView(clearImgBtn);
        composerWrap.addView(attachPreviewBar, apLp);

        LinearLayout pill = new LinearLayout(this);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.CENTER_VERTICAL);
        pill.setBackground(QaiTheme.card(this, 0xFF0B1220, QaiTheme.BORDER_STRONG, 28));
        pill.setPadding(dp(6), dp(5), dp(6), dp(5));

        FrameLayout attachBtn = makeIconButton(QaiIconView.Icon.CAMERA, QaiTheme.TEXT_SECOND, 38, 0xFF131D30);
        attachBtn.setOnClickListener(v -> openImagePicker());
        LinearLayout.LayoutParams attLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        attLp.rightMargin = dp(4);
        pill.addView(attachBtn, attLp);

        btnMicWrap = new FrameLayout(this);
        btnMicWrap.setBackground(circleBg(0xFF131D30, 0));
        micIcon = new QaiIconView(this, QaiIconView.Icon.MIC, QaiTheme.TEXT_SECOND);
        btnMicWrap.addView(micIcon, new FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER));
        btnMicWrap.setOnClickListener(v -> toggleVoiceInput());
        pill.addView(btnMicWrap, new LinearLayout.LayoutParams(dp(38), dp(38)));

        promptInput = new EditText(this);
        promptInput.setHint("Message " + APP_BRAND + "...");
        promptInput.setHintTextColor(QaiTheme.TEXT_DIM);
        promptInput.setTextColor(QaiTheme.TEXT_PRIMARY);
        promptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        promptInput.setBackground(null);
        promptInput.setPadding(dp(12), dp(8), dp(10), dp(8));
        promptInput.setMaxLines(4);
        pill.addView(promptInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        btnSendWrap = new FrameLayout(this);
        btnSendWrap.setBackground(QaiTheme.rippleGradient(this, QaiTheme.BLUE, QaiTheme.CYAN, 20));
        sendIcon = new QaiIconView(this, QaiIconView.Icon.SEND, Color.WHITE);
        btnSendWrap.addView(sendIcon, new FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER));
        btnSendWrap.setOnClickListener(v -> onSendClicked());
        pill.addView(btnSendWrap, new LinearLayout.LayoutParams(dp(40), dp(40)));

        composerWrap.addView(pill, matchWrap());
        main.addView(composerWrap);

        outerRoot.addView(main, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        /* Slide-Out Side Menu Overlay */
        buildSideDrawer(outerRoot);

        setContentView(outerRoot);
    }

    private void buildSideDrawer(FrameLayout outerRoot) {
        int screenW = getResources().getDisplayMetrics().widthPixels;
        drawerWidthPx = Math.min(dp(316), (int) (screenW * 0.82f));

        drawerOverlay = new FrameLayout(this);
        drawerOverlay.setVisibility(View.GONE);

        drawerScrim = new View(this);
        drawerScrim.setBackgroundColor(0xAA000000);
        drawerScrim.setAlpha(0f);
        drawerScrim.setOnClickListener(v -> closeDrawer());
        drawerOverlay.addView(drawerScrim, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        drawerPanel = new LinearLayout(this);
        drawerPanel.setOrientation(LinearLayout.VERTICAL);
        drawerPanel.setBackgroundColor(0xFF070D19);
        drawerPanel.setTranslationX(-drawerWidthPx);
        drawerPanel.setClickable(true);

        /* Drawer Header */
        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.setPadding(dp(18), dp(16), dp(12), dp(14));

        int logoId = getResources().getIdentifier("qai_logo", "drawable", getPackageName());
        if (logoId != 0) {
            ImageView logo = new ImageView(this);
            logo.setImageResource(logoId);
            logo.setScaleType(ImageView.ScaleType.FIT_CENTER);
            LinearLayout.LayoutParams lLp = new LinearLayout.LayoutParams(dp(32), dp(32));
            lLp.rightMargin = dp(10);
            hdr.addView(logo, lLp);
        }

        LinearLayout hCol = new LinearLayout(this);
        hCol.setOrientation(LinearLayout.VERTICAL);
        TextView hTitle = new TextView(this);
        hTitle.setText(APP_BRAND);
        hTitle.setTextColor(QaiTheme.TEXT_PRIMARY);
        hTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f);
        hTitle.setTypeface(Typeface.DEFAULT_BOLD);
        hCol.addView(hTitle);

        TextView hSub = new TextView(this);
        hSub.setText(DEVICE_SHORT);
        hSub.setTextColor(QaiTheme.TEXT_DIM);
        hSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        hCol.addView(hSub);
        hdr.addView(hCol, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        FrameLayout closeBtn = makeIconButton(QaiIconView.Icon.CLOSE, QaiTheme.TEXT_MUTED, 36, 0);
        closeBtn.setOnClickListener(v -> closeDrawer());
        hdr.addView(closeBtn);
        drawerPanel.addView(hdr);

        View div = new View(this);
        div.setBackgroundColor(QaiTheme.DIVIDER);
        drawerPanel.addView(div, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1));

        ScrollView sv = new ScrollView(this);
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(dp(12), dp(12), dp(12), dp(24));

        /* Section: Model & Memory */
        addDrawerSection(body, "MODEL & MEMORY");
        LinearLayout statusCard = new LinearLayout(this);
        statusCard.setOrientation(LinearLayout.VERTICAL);
        statusCard.setBackground(QaiTheme.card(this, 0xFF0D1526, QaiTheme.BORDER, 14));
        statusCard.setPadding(dp(14), dp(12), dp(14), dp(12));
        drawerModelStatus = new TextView(this);
        drawerModelStatus.setTextColor(QaiTheme.TEXT_SECOND);
        drawerModelStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        drawerModelStatus.setLineSpacing(dp(2), 1f);
        statusCard.addView(drawerModelStatus);

        drawerRamBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        drawerRamBar.setMax(100);
        LinearLayout.LayoutParams rbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(5));
        rbLp.topMargin = dp(8);
        statusCard.addView(drawerRamBar, rbLp);
        LinearLayout.LayoutParams scLp = matchWrap();
        scLp.bottomMargin = dp(8);
        body.addView(statusCard, scLp);

        drawerModelActionLabel = addDrawerRow(body, QaiIconView.Icon.POWER, QaiTheme.CYAN,
                "Load Qwen4-35B-A3B", "Resident ARM64 engine", () -> {
                    closeDrawer();
                    if (runtime.isReady()) {
                        runtime.stop();
                        refreshAllState();
                    } else {
                        onLoadOrGrantClick();
                    }
                });

        /* Section: Startup */
        addDrawerSection(body, "STARTUP");
        swAutoLoad = addDrawerSwitch(body, QaiIconView.Icon.DOWNLOAD,
                "Load model on app startup", autoLoadModel, checked -> {
                    autoLoadModel = checked;
                    getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                            .putBoolean("auto_load_model", checked).apply();
                    Toast.makeText(this, checked
                            ? "Model will auto-load on app startup"
                            : "Manual model loading enabled", Toast.LENGTH_SHORT).show();
                });

        swBootLaunch = addDrawerSwitch(body, QaiIconView.Icon.POWER,
                "Launch at device boot", launchAtStartup, checked -> {
                    launchAtStartup = checked;
                    getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                            .putBoolean("launch_at_startup", checked).apply();
                    Toast.makeText(this, checked
                            ? APP_BRAND + " will launch after reboot"
                            : "Boot auto-launch disabled", Toast.LENGTH_SHORT).show();
                });

        /* Section: Conversation */
        addDrawerSection(body, "CONVERSATION");
        drawerChatToggleLabel = addDrawerRow(body, QaiIconView.Icon.CHAT, QaiTheme.TEXT_SECOND,
                "Show Chat Log", "Switch between minimal face and transcript", () -> {
                    closeDrawer();
                    setChatLogVisible(!chatLogVisible);
                });
        addDrawerRow(body, QaiIconView.Icon.PLUS, QaiTheme.TEXT_SECOND,
                "New Conversation", "Clear context and start fresh", () -> {
                    closeDrawer();
                    resetConversation();
                });
        addDrawerRow(body, QaiIconView.Icon.EXPORT, QaiTheme.TEXT_SECOND,
                "Export Chat", "Save as Markdown (.md) or PDF (.pdf)", () -> {
                    closeDrawer();
                    showExportDialog();
                });
        addDrawerRow(body, QaiIconView.Icon.FOLDER, QaiTheme.TEXT_SECOND,
                "Save Locations", "Auto-save folders for images & exports", () -> {
                    closeDrawer();
                    showFoldersDialog();
                });

        /* Section: Voice & Assistant */
        addDrawerSection(body, "VOICE & ASSISTANT");
        swTts = addDrawerSwitch(body, QaiIconView.Icon.SPEAKER_ON,
                "Voice replies (TTS)", ttsAutoSpeak, checked -> {
                    ttsAutoSpeak = checked;
                    getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                            .putBoolean("tts_auto_speak", checked).apply();
                    if (!checked) stopSpeaking();
                    updateSpeakerUi();
                });
        drawerVoiceSubtitle = addDrawerRowSubtitle(body, QaiIconView.Icon.VOLUME, QaiTheme.TEXT_SECOND,
                "AI Voice", QaiVoiceManager.summary(getSharedPreferences("qai_prefs", MODE_PRIVATE)), () -> {
                    closeDrawer();
                    showVoicePickerDialog();
                });
        addDrawerRow(body, QaiIconView.Icon.MIC, QaiTheme.CYAN,
                "Default Digital Assistant", "Choose " + APP_BRAND + " over Gemini", () -> {
                    closeDrawer();
                    openDefaultAssistantSettings();
                });

        /* Section: Capabilities */
        addDrawerSection(body, "CAPABILITIES");
        addDrawerRow(body, QaiIconView.Icon.TOOLS, QaiTheme.AMBER,
                "Device Tools", "13 Android actions & vitals", () -> {
                    closeDrawer();
                    showToolsDialog();
                });
        drawerImgSubtitle = addDrawerRowSubtitle(body, QaiIconView.Icon.IMAGE, QaiTheme.TEXT_SECOND,
                "Image Generation", "SDXS-512 · SD-Turbo", () -> {
                    closeDrawer();
                    showImageGenDialog();
                });
        drawerApiSubtitle = addDrawerRowSubtitle(body, QaiIconView.Icon.API, QaiTheme.TEXT_SECOND,
                "OpenAI API & Wear Bridge", "Local HTTP endpoint & mDNS", () -> {
                    closeDrawer();
                    showApiDialog();
                });
        drawerClusterSubtitle = addDrawerRowSubtitle(body, QaiIconView.Icon.TOOLS, QaiTheme.CYAN,
                "Device Cluster", clusterManager.drawerSubtitle(), () -> {
                    closeDrawer();
                    showClusterDialog();
                });
        addDrawerRow(body, QaiIconView.Icon.WATCH, QaiTheme.GREEN,
                "Wear OS Watch App", "Install QAI-WearOS.apk on watch", () -> {
                    closeDrawer();
                    showWatchInstallGuide();
                });

        sv.addView(body);
        drawerPanel.addView(sv, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        FrameLayout.LayoutParams dpLp = new FrameLayout.LayoutParams(
                drawerWidthPx, FrameLayout.LayoutParams.MATCH_PARENT, Gravity.START);
        drawerOverlay.addView(drawerPanel, dpLp);
        outerRoot.addView(drawerOverlay, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
    }

    private void addDrawerSection(LinearLayout parent, String title) {
        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(QaiTheme.TEXT_DIM);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setLetterSpacing(0.10f);
        tv.setPadding(dp(10), dp(14), dp(10), dp(6));
        parent.addView(tv);
    }

    private TextView addDrawerRow(LinearLayout parent, QaiIconView.Icon icon, int tint,
                                  String title, String subtitle, Runnable onClick) {
        TextView[] holder = new TextView[1];
        LinearLayout row = buildDrawerRowBase(icon, tint, title, subtitle, holder, null, onClick);
        parent.addView(row, matchWrap());
        return holder[0];
    }

    private TextView addDrawerRowSubtitle(LinearLayout parent, QaiIconView.Icon icon, int tint,
                                          String title, String subtitle, Runnable onClick) {
        TextView[] subHolder = new TextView[1];
        LinearLayout row = buildDrawerRowBase(icon, tint, title, subtitle, null, subHolder, onClick);
        parent.addView(row, matchWrap());
        return subHolder[0];
    }

    private LinearLayout buildDrawerRowBase(QaiIconView.Icon icon, int tint, String title,
                                            String subtitle, TextView[] titleOut, TextView[] subOut,
                                            Runnable onClick) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setBackground(QaiTheme.rippleCard(this, Color.TRANSPARENT, Color.TRANSPARENT, 12));
        row.setPadding(dp(10), dp(10), dp(10), dp(10));
        row.setOnClickListener(v -> onClick.run());

        QaiIconView iv = new QaiIconView(this, icon, tint);
        LinearLayout.LayoutParams iLp = new LinearLayout.LayoutParams(dp(20), dp(20));
        iLp.rightMargin = dp(12);
        row.addView(iv, iLp);

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(QaiTheme.TEXT_PRIMARY);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        col.addView(tv);
        if (titleOut != null) titleOut[0] = tv;

        if (subtitle != null && !subtitle.isEmpty()) {
            TextView sv = new TextView(this);
            sv.setText(subtitle);
            sv.setTextColor(QaiTheme.TEXT_DIM);
            sv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            col.addView(sv);
            if (subOut != null) subOut[0] = sv;
        }
        row.addView(col, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        return row;
    }

    private interface BoolListener { void onChange(boolean value); }

    private Switch addDrawerSwitch(LinearLayout parent, QaiIconView.Icon icon, String label,
                                   boolean initial, BoolListener listener) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(dp(10), dp(8), dp(8), dp(8));

        QaiIconView iv = new QaiIconView(this, icon, QaiTheme.TEXT_SECOND);
        LinearLayout.LayoutParams iLp = new LinearLayout.LayoutParams(dp(20), dp(20));
        iLp.rightMargin = dp(12);
        row.addView(iv, iLp);

        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(QaiTheme.TEXT_PRIMARY);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        row.addView(tv, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        Switch sw = new Switch(this);
        sw.setChecked(initial);
        sw.setOnCheckedChangeListener((b, isChecked) -> listener.onChange(isChecked));
        row.addView(sw);

        row.setOnClickListener(v -> sw.toggle());
        parent.addView(row, matchWrap());
        return sw;
    }

    private void toggleDrawer() {
        if (drawerOpen) closeDrawer();
        else openDrawer();
    }

    private void openDrawer() {
        refreshDrawerState();
        drawerOpen = true;
        drawerOverlay.setVisibility(View.VISIBLE);
        drawerScrim.animate().alpha(1f).setDuration(200).start();
        drawerPanel.animate().translationX(0f).setDuration(240)
                .setInterpolator(new DecelerateInterpolator()).start();
    }

    private void closeDrawer() {
        if (!drawerOpen) return;
        drawerOpen = false;
        drawerScrim.animate().alpha(0f).setDuration(180).start();
        drawerPanel.animate().translationX(-drawerWidthPx).setDuration(200)
                .setInterpolator(new DecelerateInterpolator())
                .withEndAction(() -> drawerOverlay.setVisibility(View.GONE)).start();
    }

    private void setChatLogVisible(boolean visible) {
        chatLogVisible = visible;
        chatScroll.setVisibility(visible ? View.VISIBLE : View.GONE);
        LinearLayout.LayoutParams faceLp = (LinearLayout.LayoutParams) faceView.getLayoutParams();
        if (visible) {
            faceLp.height = dp(148);
            faceLp.weight = 0f;
            faceCaption.setVisibility(View.GONE);
            faceMeta.setVisibility(View.GONE);
        } else {
            faceLp.height = 0;
            faceLp.weight = 1f;
            faceCaption.setVisibility(View.VISIBLE);
            faceMeta.setVisibility(View.VISIBLE);
        }
        faceView.setLayoutParams(faceLp);
        if (drawerChatToggleLabel != null) {
            drawerChatToggleLabel.setText(visible ? "Hide Chat Log" : "Show Chat Log");
        }
        if (visible) scrollToBottom();
    }

    /* ==================== STATE REFRESH ==================== */

    private void refreshAllState() {
        boolean permOk = hasAllFilesAccess();
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);

        if (runtime.isReady()) {
            setStatusDot(QaiTheme.GREEN, "Ready");
            if (!generating && !listening) {
                faceView.setState(QaiFaceView.STATE_IDLE);
                if (chatHistory.isEmpty()) {
                    faceCaption.setText("Tap eyes to speak");
                    faceMeta.setText(runtime.getHotExperts() + "/256 hot experts ready");
                }
            }
        } else if (loadingModel) {
            setStatusDot(QaiTheme.CYAN, "Loading");
            faceView.setState(QaiFaceView.STATE_LOADING);
        } else if (!permOk) {
            setStatusDot(QaiTheme.AMBER, "Storage");
            faceView.setState(QaiFaceView.STATE_IDLE);
            faceCaption.setText("Open menu to grant storage access");
            faceMeta.setText("");
        } else if (!st.ready) {
            setStatusDot(QaiTheme.RED, "No Pack");
            faceView.setState(QaiFaceView.STATE_IDLE);
            faceCaption.setText("Model pack missing (" + st.foundCount + "/" + st.totalCount + ")");
            faceMeta.setText(st.dir.getAbsolutePath());
        } else {
            setStatusDot(QaiTheme.CYAN, "Standby");
            faceView.setState(QaiFaceView.STATE_IDLE);
            faceCaption.setText("Ready to load Qwen4-35B-A3B");
            faceMeta.setText("Open menu to load model");
        }

        updateSpeakerUi();
        refreshDrawerState();
    }

    private void refreshDrawerState() {
        if (drawerModelStatus == null) return;
        double avail = Qwen4Runtime.readAvailableRamGb();
        double total = Qwen4Runtime.readDeviceRamGb();
        int hot = Qwen4Runtime.computeHotExperts(avail);
        int usedPct = (int) Math.max(0, Math.min(100, Math.round(100.0 * (total - avail) / total)));
        drawerRamBar.setProgress(usedPct);

        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        drawerModelStatus.setText(String.format(Locale.US,
                "Pack: %d/%d files (%.1f GB)\nRAM: %.1f / %.1f GB free (%d hot experts)\nStatus: %s",
                st.foundCount, st.totalCount, st.totalBytes / 1e9, avail, total, hot,
                runtime.isReady() ? "Loaded" : (loadingModel ? "Loading..." : "Unloaded")));

        drawerModelActionLabel.setText(runtime.isReady()
                ? "Unload Qwen4-35B-A3B"
                : (hasAllFilesAccess() ? "Load Qwen4-35B-A3B" : "Grant Storage Access"));

        if (swAutoLoad != null && swAutoLoad.isChecked() != autoLoadModel) swAutoLoad.setChecked(autoLoadModel);
        if (swBootLaunch != null && swBootLaunch.isChecked() != launchAtStartup) swBootLaunch.setChecked(launchAtStartup);
        if (swTts != null && swTts.isChecked() != ttsAutoSpeak) swTts.setChecked(ttsAutoSpeak);

        if (drawerChatToggleLabel != null) {
            drawerChatToggleLabel.setText(chatLogVisible ? "Hide Chat Log" : "Show Chat Log");
        }
        if (drawerImgSubtitle != null) {
            drawerImgSubtitle.setText("Selected: " + ImageGenRuntime.displayNameForKey(selectedImageModelKey));
        }
        if (drawerVoiceSubtitle != null) {
            drawerVoiceSubtitle.setText(QaiVoiceManager.summary(getSharedPreferences("qai_prefs", MODE_PRIVATE)));
        }
        if (drawerApiSubtitle != null) {
            drawerApiSubtitle.setText(apiServer.isRunning()
                    ? ("Live on " + OpenAiServer.getLocalIpAddress() + ":" + apiServer.getPort())
                    : "Local HTTP endpoint & Wear bridge");
        }
        if (drawerClusterSubtitle != null && clusterManager != null) {
            drawerClusterSubtitle.setText(clusterManager.drawerSubtitle());
        }
    }

    private void setStatusDot(int color, String text) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(color);
        statusDot.setBackground(d);
        headerStatusText.setText(text);
        headerStatusText.setTextColor(color);
    }

    private void updateSpeakerUi() {
        if (speakerIcon == null) return;
        speakerIcon.setIcon(ttsAutoSpeak ? QaiIconView.Icon.SPEAKER_ON : QaiIconView.Icon.SPEAKER_OFF);
        speakerIcon.setTint(ttsAutoSpeak ? QaiTheme.CYAN : QaiTheme.TEXT_DIM);
    }

    /* ==================== MODEL LOADING ==================== */

    private void onLoadOrGrantClick() {
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) {
            Toast.makeText(this, "Model pack missing at " + st.dir.getAbsolutePath(), Toast.LENGTH_LONG).show();
            return;
        }
        startQwen4Engine();
    }

    private void startQwen4Engine() {
        if (loadingModel || runtime.isReady()) return;
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) return;

        loadingModel = true;
        faceView.setState(QaiFaceView.STATE_LOADING);
        faceCaption.setText("Waking up Qwen4-35B-A3B...");
        faceMeta.setText("Allocating hot expert cache");
        refreshAllState();

        executor.execute(() -> {
            try {
                runtime.start(getApplicationContext(), st.dir, msg -> runOnUiThread(() -> {
                    faceMeta.setText(msg);
                    if (drawerModelStatus != null) drawerModelStatus.setText(msg);
                }));
                runOnUiThread(() -> {
                    loadingModel = false;
                    faceView.setState(QaiFaceView.STATE_IDLE);
                    refreshAllState();
                    Toast.makeText(this, "Qwen4-35B-A3B Ready", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    loadingModel = false;
                    faceView.setState(QaiFaceView.STATE_IDLE);
                    faceCaption.setText("Failed to load model");
                    faceMeta.setText(e.getMessage());
                    refreshAllState();
                });
            }
        });
    }

    /* ==================== SIDE MENU DIALOGS ==================== */

    private void showVoicePickerDialog() {
        if (!ttsReady || tts == null) {
            Toast.makeText(this, "Text-to-Speech engine still initializing...", Toast.LENGTH_SHORT).show();
            return;
        }
        final SharedPreferences prefs = getSharedPreferences("qai_prefs", MODE_PRIVATE);
        final String[] selPreset = new String[] {
                prefs.getString(QaiVoiceManager.PREF_PRESET_ID, QaiVoiceManager.PRESETS[0].id)
        };
        final String[] selVoice = new String[] {
                prefs.getString(QaiVoiceManager.PREF_VOICE_NAME, "")
        };

        ScrollView sv = new ScrollView(this);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(12), dp(18), dp(10));

        TextView pTitle = new TextView(this);
        pTitle.setText("VOICE PERSONALITY");
        pTitle.setTextColor(QaiTheme.TEXT_DIM);
        pTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        pTitle.setTypeface(Typeface.DEFAULT_BOLD);
        pTitle.setLetterSpacing(0.10f);
        pTitle.setPadding(0, 0, 0, dp(6));
        box.addView(pTitle);

        final List<Button> presetBtns = new ArrayList<>();
        for (QaiVoiceManager.Preset preset : QaiVoiceManager.PRESETS) {
            Button b = QaiTheme.secondaryButton(this, preset.label, QaiTheme.BORDER, QaiTheme.TEXT_SECOND);
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            b.setOnClickListener(v -> {
                selPreset[0] = preset.id;
                updateVoicePresetButtons(presetBtns, selPreset[0]);
                QaiVoiceManager.preview(tts, selVoice[0], selPreset[0]);
            });
            LinearLayout.LayoutParams lp = matchWrap();
            lp.bottomMargin = dp(6);
            box.addView(b, lp);
            presetBtns.add(b);
        }
        updateVoicePresetButtons(presetBtns, selPreset[0]);

        final List<android.speech.tts.Voice> voices = QaiVoiceManager.getAvailableVoices(tts);
        TextView vTitle = new TextView(this);
        vTitle.setText("INSTALLED VOICE (" + (voices.size() + 1) + ")");
        vTitle.setTextColor(QaiTheme.TEXT_DIM);
        vTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        vTitle.setTypeface(Typeface.DEFAULT_BOLD);
        vTitle.setLetterSpacing(0.10f);
        vTitle.setPadding(0, dp(12), 0, dp(6));
        box.addView(vTitle);

        final List<Button> voiceBtns = new ArrayList<>();
        final List<String> voiceNames = new ArrayList<>();
        voiceNames.add("");
        Button defBtn = QaiTheme.secondaryButton(this, "System Default", QaiTheme.BORDER, QaiTheme.TEXT_SECOND);
        defBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        defBtn.setOnClickListener(v -> {
            selVoice[0] = "";
            updateVoiceButtons(voiceBtns, voiceNames, selVoice[0]);
            QaiVoiceManager.preview(tts, selVoice[0], selPreset[0]);
        });
        LinearLayout.LayoutParams dLp = matchWrap();
        dLp.bottomMargin = dp(6);
        box.addView(defBtn, dLp);
        voiceBtns.add(defBtn);

        for (int i = 0; i < voices.size(); i++) {
            final android.speech.tts.Voice vv = voices.get(i);
            final String vName = vv.getName();
            voiceNames.add(vName);
            Button vb = QaiTheme.secondaryButton(this,
                    QaiVoiceManager.friendlyVoiceLabel(vv, i), QaiTheme.BORDER, QaiTheme.TEXT_SECOND);
            vb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            vb.setOnClickListener(v -> {
                selVoice[0] = vName;
                updateVoiceButtons(voiceBtns, voiceNames, selVoice[0]);
                QaiVoiceManager.preview(tts, selVoice[0], selPreset[0]);
            });
            LinearLayout.LayoutParams vl = matchWrap();
            vl.bottomMargin = dp(6);
            box.addView(vb, vl);
            voiceBtns.add(vb);
        }
        updateVoiceButtons(voiceBtns, voiceNames, selVoice[0]);

        sv.addView(box);
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Choose AI Voice")
                .setView(sv)
                .setNeutralButton("Preview", (d, w) -> {
                    QaiVoiceManager.preview(tts, selVoice[0], selPreset[0]);
                })
                .setNegativeButton("Cancel", (d, w) -> QaiVoiceManager.applyTo(tts, prefs))
                .setPositiveButton("Save", (d, w) -> {
                    prefs.edit()
                            .putString(QaiVoiceManager.PREF_PRESET_ID, selPreset[0])
                            .putString(QaiVoiceManager.PREF_VOICE_NAME, selVoice[0])
                            .apply();
                    QaiVoiceManager.applyVoiceAndPreset(tts, selVoice[0], selPreset[0]);
                    refreshDrawerState();
                    Toast.makeText(this, "Voice set: " + QaiVoiceManager.summary(prefs), Toast.LENGTH_SHORT).show();
                })
                .show();
    }

    private void updateVoicePresetButtons(List<Button> btns, String selectedId) {
        for (int i = 0; i < btns.size() && i < QaiVoiceManager.PRESETS.length; i++) {
            boolean sel = QaiVoiceManager.PRESETS[i].id.equals(selectedId);
            btns.get(i).setBackground(QaiTheme.rippleCard(this,
                    sel ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                    sel ? QaiTheme.CYAN : QaiTheme.BORDER, 10));
            btns.get(i).setTextColor(sel ? Color.WHITE : QaiTheme.TEXT_MUTED);
        }
    }

    private void updateVoiceButtons(List<Button> btns, List<String> names, String selectedName) {
        for (int i = 0; i < btns.size() && i < names.size(); i++) {
            boolean sel = names.get(i).equals(selectedName);
            btns.get(i).setBackground(QaiTheme.rippleCard(this,
                    sel ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                    sel ? QaiTheme.CYAN : QaiTheme.BORDER, 10));
            btns.get(i).setTextColor(sel ? Color.WHITE : QaiTheme.TEXT_MUTED);
        }
    }

    private void showToolsDialog() {
        ScrollView sv = new ScrollView(this);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(12), dp(18), dp(12));

        Intent bat = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int pct = -1;
        if (bat != null) {
            int l = bat.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int s = bat.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
            if (l >= 0 && s > 0) pct = Math.round(100f * l / s);
        }
        double avail = Qwen4Runtime.readAvailableRamGb();
        double total = Qwen4Runtime.readDeviceRamGb();
        TextView vitals = new TextView(this);
        vitals.setText(String.format(Locale.US,
                "%s  |  Battery: %d%%  |  RAM: %.1f/%.1f GB free",
                DEVICE_FULL, pct, avail, total));
        vitals.setTextColor(QaiTheme.TEXT_SECOND);
        vitals.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        vitals.setPadding(0, 0, 0, dp(12));
        box.addView(vitals);

        AlertDialog[] dlgRef = new AlertDialog[1];
        for (DeviceToolExecutor.ToolSpec spec : DeviceToolExecutor.CATALOG) {
            LinearLayout row = buildDrawerRowBase(toolIconFor(spec.name), QaiTheme.CYAN,
                    spec.label, spec.sampleCommand, null, null, () -> {
                        if (dlgRef[0] != null) dlgRef[0].dismiss();
                        if ("generate_image".equals(spec.name)) {
                            runImageGeneration("minimalist glowing landscape at night");
                        } else {
                            DeviceToolExecutor.ToolResult r = DeviceToolExecutor.tryDirectCommand(this, spec.sampleCommand);
                            Toast.makeText(this, r.matched ? r.summary : spec.sampleCommand, Toast.LENGTH_SHORT).show();
                        }
                    });
            box.addView(row, matchWrap());
        }

        sv.addView(box);
        dlgRef[0] = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Device Tools")
                .setView(sv)
                .setPositiveButton("Close", null)
                .show();
    }

    private QaiIconView.Icon toolIconFor(String name) {
        if (name == null) return QaiIconView.Icon.TOOLS;
        if (name.contains("flash")) return QaiIconView.Icon.FLASH;
        if (name.contains("alarm") || name.contains("timer")) return QaiIconView.Icon.CLOCK;
        if (name.contains("volume") || name.contains("mute")) return QaiIconView.Icon.VOLUME;
        if (name.contains("app")) return QaiIconView.Icon.APPS;
        if (name.contains("battery") || name.contains("status")) return QaiIconView.Icon.BATTERY;
        if (name.contains("search") || name.contains("web")) return QaiIconView.Icon.SEARCH;
        if (name.contains("note")) return QaiIconView.Icon.NOTE;
        if (name.contains("call")) return QaiIconView.Icon.PHONE;
        if (name.contains("sms") || name.contains("text")) return QaiIconView.Icon.SMS;
        if (name.contains("image")) return QaiIconView.Icon.IMAGE;
        return QaiIconView.Icon.TOOLS;
    }

    private void showImageGenDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(14), dp(18), dp(10));

        dlgImgStatus = new TextView(this);
        dlgImgStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        dlgImgStatus.setTextColor(QaiTheme.TEXT_SECOND);
        box.addView(dlgImgStatus);

        LinearLayout selRow = new LinearLayout(this);
        selRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams srLp = matchWrap();
        srLp.topMargin = dp(10);
        srLp.bottomMargin = dp(10);

        dlgSelSdxs = QaiTheme.secondaryButton(this, "SDXS-512 (683MB)", QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
        dlgSelSdxs.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        dlgSelSdxs.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDXS);
            refreshImageDialog();
        });
        LinearLayout.LayoutParams s1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        s1.rightMargin = dp(6);
        selRow.addView(dlgSelSdxs, s1);

        dlgSelTurbo = QaiTheme.secondaryButton(this, "SD-Turbo (1.8GB)", QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
        dlgSelTurbo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        dlgSelTurbo.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDTURBO);
            refreshImageDialog();
        });
        selRow.addView(dlgSelTurbo, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        box.addView(selRow, srLp);

        dlgDlBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        dlgDlBar.setMax(100);
        dlgDlBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        dLp.bottomMargin = dp(8);
        box.addView(dlgDlBar, dLp);

        dlgDlBtn = QaiTheme.primaryButton(this, "Download Model");
        dlgDlBtn.setOnClickListener(v -> onDownloadImageModelClick());
        box.addView(dlgDlBtn, matchWrap());

        EditText pIn = makeDarkInput("", "Prompt (e.g. futuristic city at dawn)");
        LinearLayout.LayoutParams pLp = matchWrap();
        pLp.topMargin = dp(12);
        box.addView(pIn, pLp);

        refreshImageDialog();

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Image Generation")
                .setView(box)
                .setNegativeButton("Close", null)
                .setPositiveButton("Generate", (d, w) -> {
                    String p = pIn.getText().toString().trim();
                    if (!p.isEmpty()) runImageGeneration(p);
                })
                .show();
    }

    private void refreshImageDialog() {
        if (dlgImgStatus == null || dlgSelSdxs == null || dlgSelTurbo == null || dlgDlBtn == null) return;
        boolean isSdxs = ImageGenRuntime.MODEL_KEY_SDXS.equals(selectedImageModelKey);
        dlgSelSdxs.setText(isSdxs ? "SDXS-512 (Selected)" : "SDXS-512 (683MB)");
        dlgSelSdxs.setBackground(QaiTheme.rippleCard(this,
                isSdxs ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                isSdxs ? QaiTheme.BLUE : QaiTheme.BORDER, 10));
        dlgSelSdxs.setTextColor(isSdxs ? Color.WHITE : QaiTheme.TEXT_MUTED);

        dlgSelTurbo.setText(!isSdxs ? "SD-Turbo (Selected)" : "SD-Turbo (1.8GB)");
        dlgSelTurbo.setBackground(QaiTheme.rippleCard(this,
                !isSdxs ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                !isSdxs ? QaiTheme.BLUE : QaiTheme.BORDER, 10));
        dlgSelTurbo.setTextColor(!isSdxs ? Color.WHITE : QaiTheme.TEXT_MUTED);

        File exact = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
        if (downloadingModel) {
            dlgDlBtn.setText("Cancel Download");
            dlgDlBar.setVisibility(View.VISIBLE);
        } else if (exact != null) {
            int steps = ImageGenRuntime.defaultStepsFor(exact);
            dlgImgStatus.setText(String.format(Locale.US, "Installed: %s (%.0f MB, %d step%s)",
                    exact.getName(), exact.length() / 1e6, steps, steps > 1 ? "s" : ""));
            dlgImgStatus.setTextColor(QaiTheme.GREEN);
            dlgDlBtn.setText("Ready (" + (isSdxs ? "SDXS-512" : "SD-Turbo") + ")");
            dlgDlBar.setVisibility(View.GONE);
        } else {
            dlgImgStatus.setText("Selected: " + ImageGenRuntime.displayNameForKey(selectedImageModelKey) + " (not downloaded)");
            dlgImgStatus.setTextColor(QaiTheme.AMBER);
            dlgDlBtn.setText("Download " + (isSdxs ? "SDXS-512 (683 MB)" : "SD-Turbo (1.85 GB)"));
            dlgDlBar.setVisibility(View.GONE);
        }
    }

    private void showClusterDialog() {
        clusterManager.startDiscovery();
        clusterManager.refreshAllPeersAsync();

        ScrollView sv = new ScrollView(this);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(12), dp(18), dp(10));

        dlgClusterPool = new TextView(this);
        dlgClusterPool.setBackground(QaiTheme.card(this, 0xFF0D1526, QaiTheme.BORDER_STRONG, 12));
        dlgClusterPool.setPadding(dp(12), dp(10), dp(12), dp(10));
        dlgClusterPool.setTextColor(QaiTheme.CYAN);
        dlgClusterPool.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        dlgClusterPool.setLineSpacing(dp(3), 1f);
        box.addView(dlgClusterPool, matchWrap());

        /* Visual Cluster Spread / Workload Distribution Panel */
        dlgClusterSpread = new LinearLayout(this);
        dlgClusterSpread.setOrientation(LinearLayout.VERTICAL);
        dlgClusterSpread.setBackground(QaiTheme.card(this, 0xFF0A111F, QaiTheme.BORDER, 12));
        dlgClusterSpread.setPadding(dp(12), dp(10), dp(12), dp(10));
        LinearLayout.LayoutParams spLp = matchWrap();
        spLp.topMargin = dp(8);
        box.addView(dlgClusterSpread, spLp);

        Switch offloadSw = new Switch(this);
        offloadSw.setText("Spread prompts across loaded peers (round-robin)");
        offloadSw.setTextColor(QaiTheme.TEXT_PRIMARY);
        offloadSw.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        offloadSw.setChecked(clusterManager.isOffloadEnabled());
        offloadSw.setPadding(0, dp(12), 0, dp(8));
        offloadSw.setOnCheckedChangeListener((b, checked) -> clusterManager.setOffloadEnabled(checked));
        box.addView(offloadSw, matchWrap());

        dlgClusterPeerHdr = new TextView(this);
        dlgClusterPeerHdr.setTextColor(QaiTheme.TEXT_DIM);
        dlgClusterPeerHdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        dlgClusterPeerHdr.setTypeface(Typeface.DEFAULT_BOLD);
        dlgClusterPeerHdr.setPadding(0, dp(8), 0, dp(6));
        box.addView(dlgClusterPeerHdr);

        dlgClusterPeersList = new LinearLayout(this);
        dlgClusterPeersList.setOrientation(LinearLayout.VERTICAL);
        box.addView(dlgClusterPeersList, matchWrap());

        LinearLayout addRow = new LinearLayout(this);
        addRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams arLp = matchWrap();
        arLp.topMargin = dp(8);

        EditText peerIn = makeDarkInput("", "Add peer IP:Port (e.g. 192.168.1.42:8080)");
        addRow.addView(peerIn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        Button btnAdd = QaiTheme.secondaryButton(this, "Add", QaiTheme.CYAN, QaiTheme.TEXT_PRIMARY);
        LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        bLp.leftMargin = dp(6);
        btnAdd.setOnClickListener(v -> {
            String raw = peerIn.getText().toString().trim();
            if (raw.isEmpty()) return;
            String host = raw;
            int port = 8080;
            int colon = raw.lastIndexOf(':');
            if (colon > 0 && colon + 1 < raw.length()) {
                host = raw.substring(0, colon).trim();
                try { port = Integer.parseInt(raw.substring(colon + 1).trim()); }
                catch (Exception ignored) { port = 8080; }
            }
            clusterManager.addPeer(host, port, savedApiKey);
            peerIn.setText("");
            refreshClusterDialogUi();
            Toast.makeText(this, "Connecting to " + host + ":" + port + "...", Toast.LENGTH_SHORT).show();
        });
        addRow.addView(btnAdd, bLp);
        box.addView(addRow, arLp);

        refreshClusterDialogUi();

        sv.addView(box);
        AlertDialog.Builder builder = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Device Cluster")
                .setView(sv)
                .setNeutralButton(apiServer.isRunning() ? "Refresh" : "Start Bridge", null)
                .setPositiveButton("Close", null);
        dlgCluster = builder.create();
        dlgCluster.setOnDismissListener(d -> {
            dlgClusterPool = null;
            dlgClusterSpread = null;
            dlgClusterPeerHdr = null;
            dlgClusterPeersList = null;
            dlgCluster = null;
        });
        dlgCluster.show();

        /* Keep dialog open when tapping Start Bridge / Refresh so user sees live connection */
        Button neutralBtn = dlgCluster.getButton(AlertDialog.BUTTON_NEUTRAL);
        if (neutralBtn != null) {
            neutralBtn.setOnClickListener(v -> {
                if (!apiServer.isRunning()) {
                    toggleApiBridge(savedApiPort, savedApiKey);
                    neutralBtn.setText("Refresh");
                }
                clusterManager.startDiscovery();
                clusterManager.refreshAllPeersAsync();
                refreshClusterDialogUi();
                Toast.makeText(this, "Scanning & pinging cluster peers...", Toast.LENGTH_SHORT).show();
            });
        }
    }

    private void refreshClusterDialogUi() {
        if (dlgClusterPool == null || dlgClusterPeerHdr == null || dlgClusterPeersList == null) return;

        double totalRam = Qwen4Runtime.readDeviceRamGb();
        double freeRam = Qwen4Runtime.readAvailableRamGb();
        int hot = runtime.isReady() ? runtime.getHotExperts() : Qwen4Runtime.computeHotExperts(freeRam);
        QaiClusterManager.ClusterPlan plan = clusterManager.buildClusterPlan(
                runtime.isReady(), totalRam, freeRam, hot);

        dlgClusterPool.setText("CLUSTER POOL\n" + plan.summary
                + "\nThis node: " + DEVICE_SHORT
                + "\nEndpoint: " + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort
                + " (" + (apiServer.isRunning() ? "Bridge ON" : "Bridge OFF") + ")");

        if (dlgClusterSpread != null) {
            renderClusterSpreadPanel(dlgClusterSpread, totalRam, hot, apiServer.getLastTokPerSec());
        }

        List<QaiClusterManager.Peer> peers = clusterManager.getPeers();
        dlgClusterPeerHdr.setText("PAIRED PEERS (" + peers.size() + ")");
        dlgClusterPeersList.removeAllViews();

        if (peers.isEmpty()) {
            TextView empty = new TextView(this);
            empty.setText("No peers found yet. Start Bridge on both phones (same Wi-Fi or hotspot) or add IP:Port below.");
            empty.setTextColor(QaiTheme.TEXT_MUTED);
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
            empty.setPadding(0, 0, 0, dp(10));
            dlgClusterPeersList.addView(empty);
            return;
        }

        for (final QaiClusterManager.Peer p : peers) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.VERTICAL);
            row.setBackground(QaiTheme.card(this, 0xFF0A111F, p.online ? QaiTheme.GREEN : QaiTheme.BORDER, 10));
            row.setPadding(dp(10), dp(8), dp(10), dp(8));
            LinearLayout.LayoutParams rLp = matchWrap();
            rLp.bottomMargin = dp(8);

            TextView t1 = new TextView(this);
            t1.setText(p.deviceName + "  (" + p.host + ":" + p.port + ")");
            t1.setTextColor(p.online ? QaiTheme.GREEN : QaiTheme.TEXT_PRIMARY);
            t1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            t1.setTypeface(Typeface.DEFAULT_BOLD);
            row.addView(t1);

            TextView t2 = new TextView(this);
            t2.setText(p.online
                    ? String.format(Locale.US, "Connected · %dms · %.1f/%.1f GB free · %d experts · %s%s",
                            p.rttMs, p.ramFreeGb, p.ramTotalGb, p.hotExperts,
                            p.modelLoaded ? "Loaded" : "Unloaded",
                            p.tokPerSec > 0 ? String.format(Locale.US, " · %.1f tok/s", p.tokPerSec) : "")
                    : ((p.lastError != null && !p.lastError.isEmpty())
                            ? ("Error: " + p.lastError)
                            : "Not connected yet — tap Connect to ping"));
            t2.setTextColor(p.online ? QaiTheme.TEXT_SECOND : QaiTheme.AMBER);
            t2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            t2.setPadding(0, dp(2), 0, dp(6));
            row.addView(t2);

            LinearLayout actRow = new LinearLayout(this);
            actRow.setOrientation(LinearLayout.HORIZONTAL);

            Button btnPing = QaiTheme.secondaryButton(this, p.online ? "Ping" : "Connect",
                    p.online ? QaiTheme.GREEN : QaiTheme.CYAN, QaiTheme.TEXT_PRIMARY);
            btnPing.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            btnPing.setOnClickListener(v -> {
                t2.setText("Connecting...");
                t2.setTextColor(QaiTheme.CYAN);
                clusterManager.refreshPeerAsync(p);
            });
            LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            pLp.rightMargin = dp(6);
            actRow.addView(btnPing, pLp);

            final String pKey = p.key();
            Button btnRm = QaiTheme.secondaryButton(this, "Remove", QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
            btnRm.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            btnRm.setOnClickListener(v -> {
                clusterManager.removePeer(pKey);
                refreshClusterDialogUi();
                Toast.makeText(this, "Removed peer " + pKey, Toast.LENGTH_SHORT).show();
            });
            actRow.addView(btnRm, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT));

            row.addView(actRow, matchWrap());
            dlgClusterPeersList.addView(row, rLp);
        }
    }

    private void renderClusterSpreadPanel(LinearLayout container, double localRamGb,
                                          int localHot, double localTokPerSec) {
        container.removeAllViews();

        TextView hdr = new TextView(this);
        hdr.setText("WORKLOAD & MEMORY SPREAD");
        hdr.setTextColor(QaiTheme.TEXT_DIM);
        hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        hdr.setTypeface(Typeface.DEFAULT_BOLD);
        hdr.setLetterSpacing(0.08f);
        container.addView(hdr);

        TextView mode = new TextView(this);
        mode.setText("Mode: Load-Balanced Peer Offload · Single-stream TPS stays at the fastest single phone; concurrent requests scale across nodes.");
        mode.setTextColor(QaiTheme.TEXT_MUTED);
        mode.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        mode.setPadding(0, dp(3), 0, dp(8));
        container.addView(mode);

        List<QaiClusterManager.Peer> peers = clusterManager.getPeers();
        int totalHot = Math.max(1, localHot);
        int totalReq = clusterManager.getLocalRequests();
        int totalTok = clusterManager.getLocalTokens();
        double totalRam = Math.max(0.1, localRamGb);

        for (QaiClusterManager.Peer p : peers) {
            if (!p.online) continue;
            totalHot += p.hotExperts;
            totalRam += p.ramTotalGb;
            totalReq += p.requestsHandled;
            totalTok += p.tokensGenerated;
        }

        /* Stacked horizontal bar showing expert / RAM share across nodes */
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(10));
        barLp.bottomMargin = dp(8);

        int[] colors = new int[] { QaiTheme.CYAN, QaiTheme.GREEN, 0xFF818CF8, QaiTheme.AMBER };
        float localWeight = (float) Math.max(0.5, localHot);
        View localSeg = new View(this);
        localSeg.setBackgroundColor(colors[0]);
        bar.addView(localSeg, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, localWeight));

        int cIdx = 1;
        for (QaiClusterManager.Peer p : peers) {
            if (!p.online) continue;
            View seg = new View(this);
            seg.setBackgroundColor(colors[cIdx % colors.length]);
            float w = (float) Math.max(0.5, p.hotExperts);
            bar.addView(seg, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, w));
            cIdx++;
        }
        container.addView(bar, barLp);

        /* Per-node breakdown rows */
        addSpreadRow(container, colors[0], APP_BRAND + " (Local)",
                localHot, totalHot, localRamGb, totalRam,
                clusterManager.getLocalRequests(), totalReq,
                clusterManager.getLocalTokens(), totalTok, localTokPerSec);

        cIdx = 1;
        for (QaiClusterManager.Peer p : peers) {
            if (!p.online) continue;
            addSpreadRow(container, colors[cIdx % colors.length], p.deviceName,
                    p.hotExperts, totalHot, p.ramTotalGb, totalRam,
                    p.requestsHandled, totalReq,
                    p.tokensGenerated, totalTok, p.tokPerSec);
            cIdx++;
        }
    }

    private void addSpreadRow(LinearLayout container, int dotColor, String name,
                              int hot, int totalHot, double ram, double totalRam,
                              int reqs, int totalReqs, int toks, int totalToks, double tps) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setPadding(0, dp(4), 0, dp(4));

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        View dot = new View(this);
        dot.setBackground(circleBg(dotColor, 0));
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(dp(7), dp(7));
        dLp.rightMargin = dp(6);
        top.addView(dot, dLp);

        TextView label = new TextView(this);
        label.setText(name);
        label.setTextColor(QaiTheme.TEXT_PRIMARY);
        label.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        label.setTypeface(Typeface.DEFAULT_BOLD);
        top.addView(label, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView speed = new TextView(this);
        speed.setText(tps > 0 ? String.format(Locale.US, "%.1f tok/s", tps) : "idle");
        speed.setTextColor(dotColor);
        speed.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        top.addView(speed);
        row.addView(top, matchWrap());

        int expPct = (totalHot > 0) ? Math.round(100f * hot / totalHot) : 0;
        int ramPct = (totalRam > 0) ? (int) Math.round(100.0 * ram / totalRam) : 0;
        int reqPct = (totalReqs > 0) ? Math.round(100f * reqs / totalReqs) : 0;
        TextView detail = new TextView(this);
        detail.setText(String.format(Locale.US,
                "RAM: %.0f GB (%d%%) · Experts: %d (%d%%) · Work: %d req / %d tok (%d%%)",
                ram, ramPct, hot, expPct, reqs, toks, reqPct));
        detail.setTextColor(QaiTheme.TEXT_DIM);
        detail.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        detail.setPadding(dp(13), dp(1), 0, 0);
        row.addView(detail, matchWrap());

        container.addView(row, matchWrap());
    }

    private void showApiDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(14), dp(18), dp(10));

        TextView st = new TextView(this);
        st.setText(apiServer.isRunning()
                ? ("Active at http://" + OpenAiServer.getLocalIpAddress() + ":" + apiServer.getPort() + "/v1\nWear OS _qai._tcp. discovery ON")
                : "Stopped. Start to serve OpenAI-compatible HTTP API and Wear OS queries.");
        st.setTextColor(apiServer.isRunning() ? QaiTheme.GREEN : QaiTheme.TEXT_MUTED);
        st.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        box.addView(st);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams rLp = matchWrap();
        rLp.topMargin = dp(10);

        EditText portIn = makeDarkInput(String.valueOf(savedApiPort), "Port");
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(dp(84), LinearLayout.LayoutParams.WRAP_CONTENT);
        pLp.rightMargin = dp(8);
        row.addView(portIn, pLp);

        EditText keyIn = makeDarkInput(savedApiKey, "Optional API key (blank = open)");
        row.addView(keyIn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        box.addView(row, rLp);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("OpenAI API & Wear Bridge")
                .setView(box)
                .setNeutralButton("Copy URL", (d, w) -> {
                    String url = "http://" + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/v1";
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI API", url));
                    Toast.makeText(this, "Copied: " + url, Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton("Close", null)
                .setPositiveButton(apiServer.isRunning() ? "Stop Bridge" : "Start Bridge", (d, w) -> {
                    if (apiServer.isRunning()) {
                        toggleApiBridge(savedApiPort, savedApiKey);
                    } else {
                        int port = 8080;
                        try { port = Integer.parseInt(portIn.getText().toString().trim()); }
                        catch (Exception ignored) {}
                        toggleApiBridge(port, keyIn.getText().toString().trim());
                    }
                })
                .show();
    }

    private void showExportDialog() {
        if (chatHistory.isEmpty()) {
            Toast.makeText(this, "No messages to export yet.", Toast.LENGTH_SHORT).show();
            return;
        }
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Export Conversation")
                .setItems(new String[] { "Markdown (.md)", "PDF Document (.pdf)" }, (d, which) ->
                        exportCurrentChat(which == 1))
                .show();
    }

    private void showFoldersDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(14), dp(18), dp(10));

        TextView l1 = new TextView(this);
        l1.setText("Image auto-save folder:");
        l1.setTextColor(QaiTheme.TEXT_MUTED);
        l1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        box.addView(l1);

        EditText imgIn = makeDarkInput(imageSaveDir, ImageGenRuntime.OUTPUT_GALLERY_DIR);
        LinearLayout.LayoutParams lp1 = matchWrap();
        lp1.topMargin = dp(4);
        lp1.bottomMargin = dp(10);
        box.addView(imgIn, lp1);

        TextView l2 = new TextView(this);
        l2.setText("Chat export folder (.md / .pdf):");
        l2.setTextColor(QaiTheme.TEXT_MUTED);
        l2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        box.addView(l2);

        EditText expIn = makeDarkInput(exportSaveDir, ChatExporter.DEFAULT_EXPORT_DIR);
        LinearLayout.LayoutParams lp2 = matchWrap();
        lp2.topMargin = dp(4);
        box.addView(expIn, lp2);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Save Locations")
                .setView(box)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Save", (d, w) -> {
                    String ni = imgIn.getText().toString().trim();
                    String ne = expIn.getText().toString().trim();
                    if (!ni.isEmpty()) imageSaveDir = ni;
                    if (!ne.isEmpty()) exportSaveDir = ne;
                    imageRuntime.setOutputDirPath(imageSaveDir);
                    getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                            .putString("image_save_dir", imageSaveDir)
                            .putString("export_save_dir", exportSaveDir).apply();
                    Toast.makeText(this, "Folders saved", Toast.LENGTH_SHORT).show();
                })
                .show();
    }

    /* ==================== ACTIONS ==================== */

    private void selectImageModel(String key) {
        selectedImageModelKey = ImageGenRuntime.MODEL_KEY_SDTURBO.equals(key)
                ? ImageGenRuntime.MODEL_KEY_SDTURBO : ImageGenRuntime.MODEL_KEY_SDXS;
        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                .putString("selected_image_model", selectedImageModelKey).apply();
        refreshDrawerState();
    }

    private void onDownloadImageModelClick() {
        if (downloadingModel) {
            downloadCancelFlag.set(true);
            return;
        }
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        File already = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
        if (already != null) {
            Toast.makeText(this, already.getName() + " is already installed", Toast.LENGTH_SHORT).show();
            return;
        }
        String url = ImageGenRuntime.urlForKey(selectedImageModelKey);
        String fname = ImageGenRuntime.filenameForKey(selectedImageModelKey);
        downloadingModel = true;
        downloadCancelFlag.set(false);
        if (dlgDlBar != null) dlgDlBar.setProgress(0);
        refreshImageDialog();

        imageExecutor.execute(() -> ImageGenRuntime.downloadModel(
                url, fname, ImageGenRuntime.DEFAULT_MODELS_DIR, downloadCancelFlag,
                new ImageGenRuntime.DownloadListener() {
                    @Override public void onProgress(long dl, long tot) {
                        runOnUiThread(() -> {
                            if (tot > 0 && dlgDlBar != null && dlgImgStatus != null) {
                                int pct = (int) ((100L * dl) / tot);
                                dlgDlBar.setProgress(pct);
                                dlgImgStatus.setText(String.format(Locale.US, "Downloading %s: %.1f/%.1f MB (%d%%)",
                                        fname, dl / 1e6, tot / 1e6, pct));
                            }
                        });
                    }
                    @Override public void onComplete(File f) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            refreshImageDialog();
                            Toast.makeText(MainActivity.this, "Downloaded " + f.getName(), Toast.LENGTH_SHORT).show();
                        });
                    }
                    @Override public void onError(String m) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            refreshImageDialog();
                            if (dlgImgStatus != null) {
                                dlgImgStatus.setText("Error: " + m);
                                dlgImgStatus.setTextColor(QaiTheme.RED);
                            }
                        });
                    }
                }));
    }

    private void toggleApiBridge(int port, String apiKey) {
        if (apiServer.isRunning()) {
            apiServer.stop();
            stopService(new Intent(this, QaiForegroundService.class).setAction(QaiForegroundService.ACTION_STOP));
            refreshAllState();
            return;
        }
        savedApiPort = port;
        savedApiKey = apiKey;
        getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                .putInt("api_port", savedApiPort).putString("api_key", savedApiKey).apply();
        try {
            apiServer.start(savedApiPort, savedApiKey);
            clusterManager.setLocalPort(savedApiPort);
            clusterManager.startDiscovery();
            Intent fg = new Intent(this, QaiForegroundService.class)
                    .setAction(QaiForegroundService.ACTION_START)
                    .putExtra(QaiForegroundService.EXTRA_PORT, savedApiPort)
                    .putExtra(QaiForegroundService.EXTRA_DEVICE, DEVICE_FULL);
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(fg);
            else startService(fg);
            refreshAllState();
            Toast.makeText(this, "API & Wear OS Bridge live on :" + savedApiPort, Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Toast.makeText(this, "Failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void exportCurrentChat(boolean asPdf) {
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        final List<ChatExporter.ChatTurn> snap = new ArrayList<>(chatHistory);
        imageExecutor.execute(() -> {
            try {
                File outDir = new File(exportSaveDir);
                File f = asPdf
                        ? ChatExporter.exportPdf(snap, APP_BRAND, DEVICE_FULL, outDir)
                        : ChatExporter.exportMarkdown(snap, APP_BRAND, DEVICE_FULL, outDir);
                MediaScannerConnection.scanFile(getApplicationContext(),
                        new String[] { f.getAbsolutePath() }, null, null);
                runOnUiThread(() -> Toast.makeText(this, "Exported: " + f.getName(), Toast.LENGTH_LONG).show());
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this, "Export failed: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    /* ==================== VOICE STT ==================== */

    private void toggleVoiceInput() {
        if (listening) stopListening();
        else startListening();
    }

    private void startListening() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingVoiceAssist = true;
            requestPermissions(new String[] { Manifest.permission.RECORD_AUDIO }, REQ_AUDIO_PERM);
            return;
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, "Speech recognition not available", Toast.LENGTH_SHORT).show();
            return;
        }
        stopSpeaking();
        if (speechRecognizer == null) {
            speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this);
            speechRecognizer.setRecognitionListener(new RecognitionListener() {
                @Override public void onReadyForSpeech(Bundle b) { setListeningUi(true); }
                @Override public void onBeginningOfSpeech() {}
                @Override public void onRmsChanged(float rms) { if (faceView != null) faceView.setRmsLevel(rms); }
                @Override public void onBufferReceived(byte[] b) {}
                @Override public void onEndOfSpeech() { setListeningUi(false); }
                @Override public void onError(int err) { setListeningUi(false); }
                @Override public void onEvent(int t, Bundle b) {}
                @Override public void onPartialResults(Bundle partial) {
                    ArrayList<String> list = partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty()) {
                        String s = list.get(0);
                        promptInput.setText(s);
                        promptInput.setSelection(s.length());
                        faceCaption.setText(s);
                    }
                }
                @Override public void onResults(Bundle results) {
                    setListeningUi(false);
                    ArrayList<String> list = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty() && !list.get(0).trim().isEmpty()) {
                        handleUserInput(list.get(0).trim());
                    }
                }
            });
        }
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault());
        setListeningUi(true);
        speechRecognizer.startListening(intent);
    }

    private void stopListening() {
        if (speechRecognizer != null) speechRecognizer.stopListening();
        setListeningUi(false);
    }

    private void setListeningUi(boolean active) {
        listening = active;
        runOnUiThread(() -> {
            micIcon.setIcon(active ? QaiIconView.Icon.STOP : QaiIconView.Icon.MIC);
            micIcon.setTint(active ? Color.WHITE : QaiTheme.TEXT_SECOND);
            btnMicWrap.setBackground(circleBg(active ? QaiTheme.RED : 0xFF131D30, 0));
            if (active) {
                faceView.setState(QaiFaceView.STATE_LISTENING);
                faceCaption.setText("Listening...");
                faceMeta.setText("");
            } else if (!generating && !loadingModel) {
                faceView.setState(QaiFaceView.STATE_IDLE);
            }
        });
    }

    /* ==================== CHAT + VISION + TOOL CALLING ==================== */

    private void onSendClicked() {
        if (generating) {
            runtime.cancelCurrent();
            stopSpeaking();
            return;
        }
        String text = promptInput.getText().toString().trim();
        if (text.isEmpty() && pendingImageFile == null) return;
        if (text.isEmpty() && pendingImageFile != null) text = "Describe this image clearly.";
        promptInput.setText("");
        handleUserInput(text);
    }

    private void openImagePicker() {
        Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        pick.addCategory(Intent.CATEGORY_OPENABLE);
        pick.setType("image/*");
        startActivityForResult(pick, REQ_PICK_IMAGE);
    }

    private void clearAttachedImage() {
        pendingImageFile = null;
        if (attachPreviewBar != null) attachPreviewBar.setVisibility(View.GONE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            try {
                File tmpDir = new File(getCacheDir(), "qai_vision_pick");
                if (!tmpDir.exists()) tmpDir.mkdirs();
                File rawFile = new File(tmpDir, "pick_" + System.currentTimeMillis() + ".img");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(rawFile)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                File prepared = Qwen4VisionRuntime.prepareImageFile(this, rawFile);
                rawFile.delete();
                pendingImageFile = prepared;
                Bitmap thumb = BitmapFactory.decodeFile(prepared.getAbsolutePath());
                if (thumb != null) attachThumb.setImageBitmap(thumb);
                attachLabel.setText("Photo ready for Vision");
                attachPreviewBar.setVisibility(View.VISIBLE);
            } catch (Exception e) {
                Toast.makeText(this, "Could not load image: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        }
    }

    private void handleUserInput(String text) {
        stopSpeaking();
        if (text.startsWith("/imagine ") || text.startsWith("/img ")) {
            String p = text.substring(text.indexOf(' ') + 1).trim();
            if (!p.isEmpty()) runImageGeneration(p);
            return;
        }

        /* 1. Try instant on-device tool call */
        DeviceToolExecutor.ToolResult direct = DeviceToolExecutor.tryDirectCommand(this, text);
        if (direct.matched) {
            addBubble(text, true);
            chatHistory.add(new ChatExporter.ChatTurn("You", text, null, null));
            addToolChip(direct);
            BubbleViews replyBv = addBubble(direct.summary, false);
            replyBv.meta.setText("Device Tool: " + direct.toolName);
            chatHistory.add(new ChatExporter.ChatTurn("Assistant", direct.summary, null, "Tool: " + direct.toolName));
            faceCaption.setText(direct.summary);
            faceMeta.setText(direct.toolName);
            speakText(direct.summary);
            return;
        }

        final QaiClusterManager.Peer remotePeer = (pendingImageFile == null && clusterManager != null)
                ? clusterManager.pickBestRemotePeer(runtime.isReady(), apiServer.getLastTokPerSec(), generating)
                : null;
        if (remotePeer != null) {
            generating = true;
            sendIcon.setIcon(QaiIconView.Icon.STOP);
            btnSendWrap.setBackground(circleBg(QaiTheme.RED, 0));
            faceView.setState(QaiFaceView.STATE_THINKING);
            faceCaption.setText("Asking " + remotePeer.deviceName + "...");
            faceMeta.setText(remotePeer.host + ":" + remotePeer.port);
            addBubble(text, true);
            chatHistory.add(new ChatExporter.ChatTurn("You", text, null, null));
            final BubbleViews rb = addBubble("Routing to cluster peer " + remotePeer.deviceName + "...", false);
            final String sysP = "You are " + APP_BRAND + ", a concise local AI assistant on a " + DEVICE_FULL + ".";
            executor.execute(() -> {
                QaiClusterManager.RemoteReply rr = clusterManager.inferOnPeer(remotePeer, sysP, text, 512);
                runOnUiThread(() -> {
                    if (rr.ok) {
                        String meta = String.format(Locale.US, "Cluster: %s · %.1f tok/s · %dms",
                                rr.deviceName, rr.tokPerSec, rr.rttMs);
                        rb.body.setText(rr.reply);
                        rb.meta.setText(meta);
                        faceCaption.setText(rr.reply);
                        faceMeta.setText(meta);
                        chatHistory.add(new ChatExporter.ChatTurn("Assistant", rr.reply, null, meta));
                        finishGenUi();
                        speakText(rr.reply);
                    } else {
                        rb.body.setText("Cluster peer error: " + rr.error);
                        rb.body.setTextColor(QaiTheme.RED);
                        faceCaption.setText("Peer unreachable");
                        finishGenUi();
                    }
                });
            });
            return;
        }

        if (!runtime.isReady()) {
            Toast.makeText(this, "Loading Qwen4-35B-A3B first...", Toast.LENGTH_SHORT).show();
            onLoadOrGrantClick();
            return;
        }

        final File attachedPhoto = pendingImageFile;
        clearAttachedImage();

        generating = true;
        sendIcon.setIcon(QaiIconView.Icon.STOP);
        btnSendWrap.setBackground(circleBg(QaiTheme.RED, 0));
        faceView.setState(QaiFaceView.STATE_THINKING);
        faceCaption.setText(attachedPhoto != null ? "Analyzing photo..." : "Thinking...");
        faceMeta.setText("");

        BubbleViews userBv = addBubble(text, true);
        if (attachedPhoto != null) {
            setChatLogVisible(true);
            Bitmap ubmp = BitmapFactory.decodeFile(attachedPhoto.getAbsolutePath());
            if (ubmp != null) {
                ImageView uiv = new ImageView(this);
                uiv.setImageBitmap(ubmp);
                uiv.setAdjustViewBounds(true);
                uiv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                LinearLayout.LayoutParams uLp = new LinearLayout.LayoutParams(dp(200), dp(200));
                uLp.bottomMargin = dp(6);
                userBv.bubble.addView(uiv, 0, uLp);
            }
        }
        chatHistory.add(new ChatExporter.ChatTurn("You", text,
                attachedPhoto != null ? attachedPhoto.getAbsolutePath() : null, null));
        final BubbleViews ab = addBubble(attachedPhoto != null ? "Encoding image..." : "Thinking...", false);

        executor.execute(() -> {
            List<Qwen4VisionRuntime.ImageEmbedding> imgEmbeds = new ArrayList<>();
            if (attachedPhoto != null) {
                try {
                    File packDir = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).dir;
                    Qwen4VisionRuntime.ImageEmbedding emb = Qwen4VisionRuntime.encodeImage(
                            getApplicationContext(), packDir, attachedPhoto, Qwen4VisionRuntime.DEFAULT_MAX_TOKENS);
                    imgEmbeds.add(emb);
                    runOnUiThread(() -> {
                        String m = String.format(Locale.US, "Vision encoded (%dx%d) in %.1fs", emb.nx, emb.ny, emb.encodeSec);
                        ab.meta.setText(m);
                        faceMeta.setText(m);
                    });
                } catch (Exception e) {
                    runOnUiThread(() -> {
                        ab.body.setText("Vision Error: " + e.getMessage());
                        ab.body.setTextColor(QaiTheme.RED);
                        faceCaption.setText("Vision Error: " + e.getMessage());
                        finishGenUi();
                    });
                    return;
                }
            }

            Qwen4Tokenizer tok = runtime.getTokenizer();
            List<Integer> reqTokens = !imgEmbeds.isEmpty() ? new ArrayList<>() : conversationTokens;
            if (!hasSystemPrompt || !imgEmbeds.isEmpty()) {
                for (int id : Qwen4Tokenizer.ROLE_SYSTEM) reqTokens.add(id);
                reqTokens.addAll(tok.encode(
                        "You are " + APP_BRAND + ", a concise local AI assistant on a " + DEVICE_FULL + ".\n"
                        + DeviceToolExecutor.SYSTEM_TOOLS_PROMPT));
                reqTokens.add(Qwen4Tokenizer.IM_END);
                reqTokens.add(Qwen4Tokenizer.NL);
                if (imgEmbeds.isEmpty()) hasSystemPrompt = true;
            }
            for (int id : Qwen4Tokenizer.ROLE_USER) reqTokens.add(id);
            for (Qwen4VisionRuntime.ImageEmbedding emb : imgEmbeds) {
                Qwen4VisionRuntime.appendImageTokens(reqTokens, emb);
            }
            reqTokens.addAll(tok.encode(text));
            reqTokens.add(Qwen4Tokenizer.IM_END);
            reqTokens.add(Qwen4Tokenizer.NL);
            for (int id : Qwen4Tokenizer.ROLE_ASSIST) reqTokens.add(id);

            runtime.generateWithImages(new ArrayList<>(reqTokens), imgEmbeds, 512, new Qwen4Runtime.StreamListener() {
                @Override public void onPrefill(int p, int r, double s) {
                    runOnUiThread(() -> {
                        String m = String.format(Locale.US, "Prefill %.1fs", s);
                        ab.meta.setText(m);
                        faceMeta.setText(m);
                    });
                }
                @Override public void onTextUpdate(String t) {
                    runOnUiThread(() -> {
                        ab.body.setText(t);
                        faceCaption.setText(t);
                        if (chatLogVisible) scrollToBottom();
                    });
                }
                @Override public void onDone(String t, List<Integer> ids, Qwen4Runtime.GenStats st) {
                    conversationTokens.addAll(ids);
                    conversationTokens.add(Qwen4Tokenizer.IM_END);
                    conversationTokens.add(Qwen4Tokenizer.NL);

                    final boolean wasCancelled = runtime.wasCancelled();
                    final DeviceToolExecutor.ToolResult tr = !wasCancelled
                            ? DeviceToolExecutor.tryExecuteModelToolCall(MainActivity.this, t)
                            : DeviceToolExecutor.ToolResult.none();
                    final String reply = tr.matched ? tr.summary : (t.isEmpty() ? "(empty response)" : t);
                    final String meta = String.format(Locale.US, "%.1f tok/s · %d tok%s",
                            st.tokPerSec(), st.generatedTokens, wasCancelled ? " (stopped)" : "");
                    if (!wasCancelled && st.tokPerSec() > 0.0) {
                        apiServer.recordMeasuredTokPerSec(st.tokPerSec());
                    }
                    if (!wasCancelled && st.generatedTokens > 0 && clusterManager != null) {
                        clusterManager.recordLocalGeneration(st.generatedTokens);
                    }
                    chatHistory.add(new ChatExporter.ChatTurn("Assistant", reply, null, meta));

                    runOnUiThread(() -> {
                        if (tr.matched) addToolChip(tr);
                        ab.body.setText(reply);
                        ab.meta.setText(meta);
                        faceCaption.setText(reply);
                        faceMeta.setText(meta);
                        finishGenUi();
                        if (tr.imagePrompt != null) runImageGeneration(tr.imagePrompt);
                        else if (!wasCancelled) speakText(reply);
                    });
                }
                @Override public void onError(String m) {
                    runOnUiThread(() -> {
                        ab.body.setText("Error: " + m);
                        ab.body.setTextColor(QaiTheme.RED);
                        faceCaption.setText("Error: " + m);
                        finishGenUi();
                    });
                }
            });
        });
    }

    private void runImageGeneration(String prompt) {
        File model = ImageGenRuntime.findInstalledModel(selectedImageModelKey);
        if (model == null) {
            showImageGenDialog();
            Toast.makeText(this, "Download SDXS-512 or SD-Turbo first", Toast.LENGTH_SHORT).show();
            return;
        }
        setChatLogVisible(true);
        faceView.setState(QaiFaceView.STATE_THINKING);
        addBubble("/imagine " + prompt, true);
        chatHistory.add(new ChatExporter.ChatTurn("You", "/imagine " + prompt, null, null));
        final BubbleViews sb = addBubble("Generating image...", false);
        sb.meta.setText(model.getName());

        imageExecutor.execute(() -> imageRuntime.generate(
                getApplicationContext(), model, prompt, 512, 512, 0, new ImageGenRuntime.GenListener() {
                    @Override public void onProgress(String line) {
                        runOnUiThread(() -> sb.meta.setText(line));
                    }
                    @Override public void onComplete(File f, double elapsed, int steps, int w, int h) {
                        Bitmap bmp = BitmapFactory.decodeFile(f.getAbsolutePath());
                        final String meta = String.format(Locale.US, "%dx%d · %d step%s · %.1fs",
                                w, h, steps, steps > 1 ? "s" : "", elapsed);
                        chatHistory.add(new ChatExporter.ChatTurn("Assistant", prompt, f.getAbsolutePath(), meta));
                        runOnUiThread(() -> {
                            faceView.setState(QaiFaceView.STATE_IDLE);
                            sb.body.setText(prompt);
                            if (bmp != null) {
                                ImageView iv = new ImageView(MainActivity.this);
                                iv.setImageBitmap(bmp);
                                iv.setAdjustViewBounds(true);
                                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                                LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(dp(250), dp(250));
                                ivLp.topMargin = dp(8);
                                sb.bubble.addView(iv, 1, ivLp);

                                LinearLayout acts = new LinearLayout(MainActivity.this);
                                acts.setPadding(0, dp(8), 0, dp(2));
                                Button dl = QaiTheme.secondaryButton(MainActivity.this, "Save Copy",
                                        QaiTheme.BLUE, QaiTheme.TEXT_PRIMARY);
                                dl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                                dl.setOnClickListener(v -> imageExecutor.execute(() -> {
                                    try {
                                        File dst = ChatExporter.copyFileToDir(f, new File("/sdcard/Download"));
                                        MediaScannerConnection.scanFile(getApplicationContext(),
                                                new String[] { dst.getAbsolutePath() }, null, null);
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Saved: " + dst.getAbsolutePath(), Toast.LENGTH_LONG).show());
                                    } catch (Exception ex) {
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Save failed: " + ex.getMessage(), Toast.LENGTH_LONG).show());
                                    }
                                }));
                                acts.addView(dl);
                                sb.bubble.addView(acts, 2);
                            }
                            sb.meta.setText(meta);
                            scrollToBottom();
                        });
                    }
                    @Override public void onError(String m) {
                        runOnUiThread(() -> {
                            faceView.setState(QaiFaceView.STATE_IDLE);
                            sb.body.setText("Image Error: " + m);
                            sb.body.setTextColor(QaiTheme.RED);
                        });
                    }
                }));
    }

    private void addToolChip(DeviceToolExecutor.ToolResult r) {
        TextView chip = QaiTheme.badge(this, r.toolName + " : " + (r.ok ? "OK" : "Error"),
                r.ok ? QaiTheme.GREEN : QaiTheme.RED,
                r.ok ? QaiTheme.GREEN_BG : QaiTheme.RED_BG,
                r.ok ? QaiTheme.GREEN : QaiTheme.RED);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(6);
        chatContainer.addView(chip, lp);
    }

    private void finishGenUi() {
        generating = false;
        sendIcon.setIcon(QaiIconView.Icon.SEND);
        btnSendWrap.setBackground(QaiTheme.rippleGradient(this, QaiTheme.BLUE, QaiTheme.CYAN, 20));
        if (!listening && !loadingModel) faceView.setState(QaiFaceView.STATE_IDLE);
        if (chatLogVisible) scrollToBottom();
    }

    private void resetConversation() {
        if (generating) return;
        stopSpeaking();
        conversationTokens.clear();
        chatHistory.clear();
        hasSystemPrompt = false;
        chatContainer.removeAllViews();
        setChatLogVisible(false);
        faceCaption.setText(runtime.isReady() ? "Tap eyes to speak" : "Ready");
        faceMeta.setText("");
        refreshAllState();
    }

    private static class BubbleViews {
        LinearLayout bubble;
        TextView body;
        TextView meta;
    }

    private BubbleViews addBubble(String text, boolean isUser) {
        LinearLayout row = new LinearLayout(this);
        row.setGravity(isUser ? Gravity.END : Gravity.START);
        LinearLayout.LayoutParams rLp = matchWrap();
        rLp.bottomMargin = dp(10);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(isUser
                ? QaiTheme.gradientBox(this, QaiTheme.BLUE_DEEP, QaiTheme.BLUE, 18, QaiTheme.BLUE)
                : QaiTheme.card(this, 0xFF0D1526, QaiTheme.BORDER, 18));
        bubble.setPadding(dp(14), dp(10), dp(14), dp(10));

        TextView body = new TextView(this);
        body.setText(text);
        body.setTextColor(isUser ? Color.WHITE : QaiTheme.TEXT_PRIMARY);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        body.setLineSpacing(dp(3), 1f);
        body.setTextIsSelectable(true);
        body.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.80f));
        bubble.addView(body);

        TextView meta = new TextView(this);
        meta.setTextColor(QaiTheme.TEXT_DIM);
        meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        meta.setPadding(0, dp(4), 0, 0);
        if (!isUser) bubble.addView(meta);

        row.addView(bubble);
        chatContainer.addView(row, rLp);
        if (chatLogVisible) scrollToBottom();

        BubbleViews bv = new BubbleViews();
        bv.bubble = bubble;
        bv.body = body;
        bv.meta = meta;
        return bv;
    }

    /* ==================== WEAR OS INSTALLER ==================== */

    private void showWatchInstallGuide() {
        try {
            WearInstaller.saveToDownloads(this);
        } catch (Exception e) {
            Toast.makeText(this, "Failed to extract APK: " + e.getMessage(), Toast.LENGTH_LONG).show();
            return;
        }

        String sideloaderPkg = WearInstaller.findInstalledSideloader(this);
        if (sideloaderPkg != null) {
            Toast.makeText(this, "Saved to Downloads. Select QAI-WearOS.apk in sideloader.", Toast.LENGTH_LONG).show();
            WearInstaller.launchSideloader(this, sideloaderPkg);
            return;
        }

        if (!apiServer.isRunning()) toggleApiBridge(savedApiPort, savedApiKey);
        String watchUrl = "http://" + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/wear/QAI-WearOS.apk";

        TextView msg = new TextView(this);
        msg.setPadding(dp(20), dp(12), dp(20), dp(8));
        msg.setTextColor(QaiTheme.TEXT_PRIMARY);
        msg.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        msg.setLineSpacing(dp(3), 1f);
        msg.setText("QAI-WearOS.apk is saved to:\n/sdcard/Download/QAI-WearOS.apk\n\n"
                + "1. Tap Get Wear Installer 2, enable Wireless debugging on your watch, and select QAI-WearOS.apk.\n"
                + "2. Or download on your watch browser:\n" + watchUrl + "\n"
                + "3. Or via PC: adb install -r QAI-WearOS.apk");
        msg.setTextIsSelectable(true);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Install Q AI on Wear OS")
                .setView(msg)
                .setNeutralButton("Share APK", (d, w) -> {
                    try { WearInstaller.shareToWatch(this); } catch (Exception ignored) {}
                })
                .setNegativeButton("Copy URL", (d, w) -> {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI Watch URL", watchUrl));
                    Toast.makeText(this, "Copied: " + watchUrl, Toast.LENGTH_LONG).show();
                })
                .setPositiveButton("Get Wear Installer 2", (d, w) -> WearInstaller.openPlayStoreWearInstaller(this))
                .show();
    }

    /* ==================== HELPERS ==================== */

    private FrameLayout makeIconButton(QaiIconView.Icon icon, int tint, int sizeDp, int bgColor) {
        FrameLayout f = new FrameLayout(this);
        if (bgColor != 0) f.setBackground(circleBg(bgColor, 0));
        QaiIconView iv = new QaiIconView(this, icon, tint);
        f.addView(iv, new FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER));
        f.setLayoutParams(new LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp)));
        return f;
    }

    private GradientDrawable circleBg(int fill, int stroke) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(fill);
        if (stroke != 0) d.setStroke(dp(1), stroke);
        return d;
    }

    private EditText makeDarkInput(String value, String hint) {
        EditText et = new EditText(this);
        et.setText(value);
        et.setHint(hint);
        et.setHintTextColor(QaiTheme.TEXT_DIM);
        et.setTextColor(QaiTheme.TEXT_PRIMARY);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        et.setBackground(QaiTheme.card(this, QaiTheme.BG_ABYSS, QaiTheme.BORDER, 10));
        et.setPadding(dp(12), dp(8), dp(12), dp(8));
        return et;
    }

    private boolean hasAllFilesAccess() {
        return Build.VERSION.SDK_INT < 30 || Environment.isExternalStorageManager();
    }

    private void requestAllFilesPermission() {
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                        Uri.parse("package:" + getPackageName())));
            } catch (Exception e) {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            }
        }
    }

    private void openDefaultAssistantSettings() {
        try { startActivity(new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS)); }
        catch (Exception e) {
            try { startActivity(new Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS)); }
            catch (Exception ignored) {}
        }
    }

    @Override
    public void onRequestPermissionsResult(int req, String[] perms, int[] res) {
        super.onRequestPermissionsResult(req, perms, res);
        if (req == REQ_AUDIO_PERM && res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED && pendingVoiceAssist) {
            pendingVoiceAssist = false;
            startListening();
        }
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private void scrollToBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(ScrollView.FOCUS_DOWN));
    }

    private int dp(int v) { return QaiTheme.dp(this, v); }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (speechRecognizer != null) speechRecognizer.destroy();
        if (tts != null) { tts.stop(); tts.shutdown(); }
        if (clusterManager != null) clusterManager.shutdown();
        apiServer.stop();
        imageRuntime.cancel();
        runtime.stop();
        executor.shutdownNow();
        imageExecutor.shutdownNow();
    }
}

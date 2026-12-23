package com.qpixelai.app;

import android.content.Context;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.NetworkInterface;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Lightweight zero-dependency OpenAI-compatible HTTP/1.1 API server.
 * Supports:
 *   - GET  /health
 *   - GET  /v1/models
 *   - POST /v1/chat/completions (both streaming SSE and non-streaming JSON)
 *   - Optional API key authentication (open access when apiKey is empty)
 */
public class OpenAiServer {
    public static final String MODEL_ID = "qwen4-35b-a3b";

    private final Context appContext;
    private final Qwen4Runtime runtime;
    private final ImageGenRuntime imageRuntime;
    private final String deviceLabel;
    private ServerSocket serverSocket;
    private ExecutorService clientPool;
    private Thread acceptThread;
    private volatile boolean running = false;
    private volatile boolean busy = false;
    private volatile double lastTokPerSec = 0.0;
    private volatile int clusterPeerCount = 0;
    private volatile String clusterRole = "leader";
    private volatile String clusterNodeId = "";
    private volatile int port = 8080;
    private volatile String apiKey = "";

    public void recordMeasuredTokPerSec(double tps) {
        if (tps > 0.0) this.lastTokPerSec = tps;
    }

    public double getLastTokPerSec() {
        return lastTokPerSec;
    }

    public boolean isBusy() {
        return busy;
    }

    public void setClusterMeta(String role, int peerCount) {
        this.clusterRole = (role != null && !role.isEmpty()) ? role : "leader";
        this.clusterPeerCount = Math.max(0, peerCount);
    }

    public void setClusterNodeId(String nodeId) {
        this.clusterNodeId = (nodeId != null) ? nodeId : "";
    }

    public OpenAiServer(Context appContext, Qwen4Runtime runtime, ImageGenRuntime imageRuntime, String deviceLabel) {
        this.appContext = appContext;
        this.runtime = runtime;
        this.imageRuntime = imageRuntime;
        this.deviceLabel = deviceLabel;
    }

    public boolean isRunning() {
        return running;
    }

    public int getPort() {
        return port;
    }

    public boolean isAuthEnabled() {
        return apiKey != null && !apiKey.isEmpty();
    }

    public synchronized void start(int bindPort, String optionalApiKey) throws Exception {
        stop();
        this.port = (bindPort > 0 && bindPort < 65536) ? bindPort : 8080;
        this.apiKey = (optionalApiKey != null) ? optionalApiKey.trim() : "";

        serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(this.port));
        clientPool = Executors.newCachedThreadPool();
        running = true;

        acceptThread = new Thread(() -> {
            while (running) {
                try {
                    Socket sock = serverSocket.accept();
                    clientPool.execute(() -> handleClient(sock));
                } catch (Exception ignored) {
                    if (!running) break;
                }
            }
        }, "qpixel-openai-accept");
        acceptThread.setDaemon(true);
        acceptThread.start();
    }

    public synchronized void stop() {
        running = false;
        try { if (serverSocket != null) serverSocket.close(); } catch (Exception ignored) {}
        serverSocket = null;
        if (clientPool != null) {
            clientPool.shutdownNow();
            clientPool = null;
        }
    }

    public static String getLocalIpAddress() {
        try {
            Enumeration<NetworkInterface> ifaces = NetworkInterface.getNetworkInterfaces();
            for (NetworkInterface nif : Collections.list(ifaces)) {
                if (!nif.isUp() || nif.isLoopback()) continue;
                for (InetAddress addr : Collections.list(nif.getInetAddresses())) {
                    if (addr instanceof Inet4Address && !addr.isLoopbackAddress()) {
                        return addr.getHostAddress();
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return "127.0.0.1";
    }

    private void handleClient(Socket sock) {
        try (Socket s = sock) {
            s.setSoTimeout(300000);
            InputStream rawIn = new BufferedInputStream(s.getInputStream());
            OutputStream out = s.getOutputStream();

            /* Read HTTP request headers */
            ByteArrayOutputStream hdrBuf = new ByteArrayOutputStream(1024);
            int prev = -1, cur, crlfCount = 0;
            while ((cur = rawIn.read()) != -1) {
                hdrBuf.write(cur);
                if (prev == '\r' && cur == '\n') {
                    crlfCount++;
                    if (crlfCount == 2) break;
                } else if (cur != '\r') {
                    crlfCount = 0;
                }
                prev = cur;
                if (hdrBuf.size() > 65536) {
                    sendJson(out, 431, "{\"error\":{\"message\":\"Headers too large\"}}");
                    return;
                }
            }
            if (hdrBuf.size() == 0) return;

            String hdrStr = new String(hdrBuf.toByteArray(), StandardCharsets.UTF_8);
            String[] lines = hdrStr.split("\r\n");
            if (lines.length == 0) return;
            String[] reqLine = lines[0].split(" ");
            if (reqLine.length < 2) return;

            String method = reqLine[0].toUpperCase(Locale.US);
            String path = reqLine[1];
            int qIdx = path.indexOf('?');
            if (qIdx >= 0) path = path.substring(0, qIdx);

            Map<String, String> headers = new HashMap<>();
            for (int i = 1; i < lines.length; i++) {
                int colon = lines[i].indexOf(':');
                if (colon > 0) {
                    headers.put(lines[i].substring(0, colon).trim().toLowerCase(Locale.US),
                            lines[i].substring(colon + 1).trim());
                }
            }

            if ("OPTIONS".equals(method)) {
                String resp = "HTTP/1.1 204 No Content\r\n"
                        + corsHeaders()
                        + "Content-Length: 0\r\nConnection: close\r\n\r\n";
                out.write(resp.getBytes(StandardCharsets.UTF_8));
                out.flush();
                return;
            }

            /* Direct LAN download of the bundled Wear OS companion APK (no API key required) */
            if ("GET".equals(method) && "/wear/QAI-WearOS.apk".equals(path)) {
                handleWearApkDownload(out);
                return;
            }

            /* Health check is always open */
            if ("GET".equals(method) && "/health".equals(path)) {
                JSONObject h = new JSONObject();
                h.put("status", "ok");
                h.put("device", deviceLabel);
                h.put("model", MODEL_ID);
                h.put("model_loaded", runtime.isReady());
                h.put("auth_required", isAuthEnabled());
                h.put("wear_bridge", true);
                h.put("cluster_ready", true);
                sendJson(out, 200, h.toString());
                return;
            }

            /* Cluster node telemetry endpoint */
            if ("GET".equals(method) && "/v1/cluster/status".equals(path)) {
                JSONObject cs = new JSONObject();
                cs.put("status", "ok");
                cs.put("node_id", clusterNodeId);
                cs.put("device", deviceLabel);
                cs.put("model", MODEL_ID);
                cs.put("model_loaded", runtime.isReady());
                cs.put("busy", busy);
                cs.put("cluster_role", clusterRole);
                cs.put("peer_count", clusterPeerCount);
                cs.put("hot_experts", runtime.getHotExperts());
                cs.put("ram_total_gb", Math.round(Qwen4Runtime.readDeviceRamGb() * 10.0) / 10.0);
                cs.put("ram_free_gb", Math.round(Qwen4Runtime.readAvailableRamGb() * 10.0) / 10.0);
                cs.put("tok_per_sec", Math.round(lastTokPerSec * 10.0) / 10.0);
                cs.put("ip", getLocalIpAddress());
                cs.put("port", port);
                sendJson(out, 200, cs.toString());
                return;
            }

            if ("POST".equals(method) && "/v1/cluster/ping".equals(path)) {
                JSONObject pg = new JSONObject();
                pg.put("status", "ok");
                pg.put("device", deviceLabel);
                pg.put("ts", System.currentTimeMillis());
                sendJson(out, 200, pg.toString());
                return;
            }

            /* Optional Bearer API key check for /v1/* endpoints */
            if (isAuthEnabled()) {
                String auth = headers.get("authorization");
                String expected = "Bearer " + apiKey;
                if (auth == null || !auth.equals(expected)) {
                    sendJson(out, 401,
                            "{\"error\":{\"message\":\"Invalid or missing API key. Pass Authorization: Bearer <key>.\",\"type\":\"authentication_error\"}}");
                    return;
                }
            }

            if ("GET".equals(method) && ("/v1/models".equals(path) || "/models".equals(path))) {
                JSONObject modelObj = new JSONObject();
                modelObj.put("id", MODEL_ID);
                modelObj.put("object", "model");
                modelObj.put("created", System.currentTimeMillis() / 1000L);
                modelObj.put("owned_by", "qpixelai-local");
                JSONArray data = new JSONArray();
                data.put(modelObj);
                JSONObject resp = new JSONObject();
                resp.put("object", "list");
                resp.put("data", data);
                sendJson(out, 200, resp.toString());
                return;
            }

            if ("GET".equals(method) && "/v1/wear/status".equals(path)) {
                JSONObject st = new JSONObject();
                st.put("status", "ok");
                st.put("device", deviceLabel);
                st.put("model", MODEL_ID);
                st.put("model_loaded", runtime.isReady());
                st.put("hot_experts", runtime.getHotExperts());
                st.put("ram_free_gb", Math.round(Qwen4Runtime.readAvailableRamGb() * 10.0) / 10.0);
                st.put("tools_enabled", true);
                st.put("ip", getLocalIpAddress());
                st.put("port", port);
                sendJson(out, 200, st.toString());
                return;
            }

            if ("POST".equals(method) && ("/v1/chat/completions".equals(path) || "/chat/completions".equals(path)
                    || "/v1/images/generations".equals(path) || "/images/generations".equals(path)
                    || "/v1/wear/query".equals(path)
                    || "/v1/cluster/infer".equals(path))) {
                int contentLen = 0;
                try {
                    if (headers.containsKey("content-length")) {
                        contentLen = Integer.parseInt(headers.get("content-length"));
                    }
                } catch (Exception ignored) {}

                if (contentLen <= 0 || contentLen > 20 * 1024 * 1024) {
                    sendJson(out, 400, "{\"error\":{\"message\":\"Invalid Content-Length\"}}");
                    return;
                }

                byte[] bodyBytes = new byte[contentLen];
                int readTotal = 0;
                while (readTotal < contentLen) {
                    int n = rawIn.read(bodyBytes, readTotal, contentLen - readTotal);
                    if (n < 0) break;
                    readTotal += n;
                }
                String bodyStr = new String(bodyBytes, 0, readTotal, StandardCharsets.UTF_8);
                if (path.contains("/images/generations")) {
                    handleImageGeneration(out, bodyStr);
                } else if (path.equals("/v1/wear/query")) {
                    handleWearQuery(out, bodyStr);
                } else if (path.equals("/v1/cluster/infer")) {
                    handleClusterInfer(out, bodyStr);
                } else {
                    handleChatCompletions(out, bodyStr);
                }
                return;
            }

            sendJson(out, 404, "{\"error\":{\"message\":" + JSONObject.quote("Not found: " + path) + "}}");
        } catch (Exception ignored) {
        }
    }

    private void handleClusterInfer(OutputStream out, String bodyStr) throws Exception {
        if (!runtime.isReady()) {
            sendJson(out, 503, "{\"error\":\"Model not loaded on " + deviceLabel + "\"}");
            return;
        }
        JSONObject req;
        try {
            req = new JSONObject(bodyStr);
        } catch (Exception e) {
            sendJson(out, 400, "{\"error\":\"Invalid JSON body\"}");
            return;
        }
        String prompt = req.optString("prompt", "").trim();
        String sysPrompt = req.optString("system_prompt", "").trim();
        int maxTokens = req.optInt("max_tokens", 512);
        if (prompt.isEmpty()) {
            sendJson(out, 400, "{\"error\":\"'prompt' is required\"}");
            return;
        }

        Qwen4Tokenizer tok = runtime.getTokenizer();
        List<Integer> reqTokens = new ArrayList<>();
        if (!sysPrompt.isEmpty()) {
            for (int id : Qwen4Tokenizer.ROLE_SYSTEM) reqTokens.add(id);
            reqTokens.addAll(tok.encode(sysPrompt));
            reqTokens.add(Qwen4Tokenizer.IM_END);
            reqTokens.add(Qwen4Tokenizer.NL);
        }
        for (int id : Qwen4Tokenizer.ROLE_USER) reqTokens.add(id);
        reqTokens.addAll(tok.encode(prompt));
        reqTokens.add(Qwen4Tokenizer.IM_END);
        reqTokens.add(Qwen4Tokenizer.NL);
        for (int id : Qwen4Tokenizer.ROLE_ASSIST) reqTokens.add(id);

        final String[] replyHolder = new String[] { "" };
        final double[] tpsHolder = new double[] { 0.0 };
        final int[] genTokHolder = new int[] { 0 };
        final double[] decSecHolder = new double[] { 0.0 };
        final String[] errHolder = new String[] { null };
        final Object doneLock = new Object();
        final boolean[] finished = new boolean[] { false };

        busy = true;
        try {
            runtime.generate(reqTokens, maxTokens, new Qwen4Runtime.StreamListener() {
                @Override public void onPrefill(int p, int r, double s) {}
                @Override public void onTextUpdate(String t) {}
                @Override public void onDone(String t, List<Integer> ids, Qwen4Runtime.GenStats st) {
                    synchronized (doneLock) {
                        replyHolder[0] = t;
                        tpsHolder[0] = st.tokPerSec();
                        genTokHolder[0] = st.generatedTokens;
                        decSecHolder[0] = st.decodeSec;
                        finished[0] = true;
                        doneLock.notifyAll();
                    }
                }
                @Override public void onError(String m) {
                    synchronized (doneLock) {
                        errHolder[0] = m;
                        finished[0] = true;
                        doneLock.notifyAll();
                    }
                }
            });
            synchronized (doneLock) {
                while (!finished[0]) doneLock.wait(500);
            }
        } finally {
            busy = false;
        }

        if (tpsHolder[0] > 0.0) lastTokPerSec = tpsHolder[0];
        if (errHolder[0] != null) {
            sendJson(out, 500, "{\"error\":" + JSONObject.quote(errHolder[0]) + "}");
            return;
        }

        JSONObject resp = new JSONObject();
        resp.put("reply", replyHolder[0]);
        resp.put("device", deviceLabel);
        resp.put("tok_per_sec", Math.round(tpsHolder[0] * 10.0) / 10.0);
        resp.put("generated_tokens", genTokHolder[0]);
        resp.put("decode_sec", Math.round(decSecHolder[0] * 100.0) / 100.0);
        sendJson(out, 200, resp.toString());
    }

    private void handleWearApkDownload(OutputStream out) throws Exception {
        if (appContext == null) {
            sendJson(out, 404, "{\"error\":{\"message\":\"Watch APK unavailable in headless mode\"}}");
            return;
        }
        File apkFile = WearInstaller.extractToInternal(appContext);
        byte[] hdr = ("HTTP/1.1 200 OK\r\n"
                + corsHeaders()
                + "Content-Type: application/vnd.android.package-archive\r\n"
                + "Content-Disposition: attachment; filename=\"QAI-WearOS.apk\"\r\n"
                + "Content-Length: " + apkFile.length() + "\r\n"
                + "Connection: close\r\n\r\n").getBytes(StandardCharsets.UTF_8);
        out.write(hdr);
        try (FileInputStream fis = new FileInputStream(apkFile)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = fis.read(buf)) > 0) out.write(buf, 0, n);
        }
        out.flush();
    }

    private void handleWearQuery(OutputStream out, String bodyStr) throws Exception {
        JSONObject req;
        try {
            req = new JSONObject(bodyStr);
        } catch (Exception e) {
            sendJson(out, 400, "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }

        String prompt = req.optString("prompt", "").trim();
        boolean execTools = req.optBoolean("execute_tools", true);
        if (prompt.isEmpty()) {
            sendJson(out, 400, "{\"error\":{\"message\":\"'prompt' is required\"}}");
            return;
        }

        /* 1. Try instant local device action tool call first (works even before Qwen4 is loaded!) */
        if (execTools && appContext != null) {
            DeviceToolExecutor.ToolResult direct = DeviceToolExecutor.tryDirectCommand(appContext, prompt);
            if (direct.matched && direct.imagePrompt == null) {
                JSONObject resp = new JSONObject();
                resp.put("reply", direct.summary);
                resp.put("tool_executed", direct.toolName);
                resp.put("tool_result", direct.summary);
                resp.put("device", deviceLabel);
                resp.put("tok_per_sec", 0);
                sendJson(out, 200, resp.toString());
                return;
            }
        }

        /* 2. Query phone's local Qwen4-35B-A3B model */
        if (!runtime.isReady()) {
            sendJson(out, 503,
                    "{\"error\":{\"message\":\"Qwen4-35B-A3B is not loaded on the phone yet. Open QAI on your phone and tap Load.\"}}");
            return;
        }

        Qwen4Tokenizer tok = runtime.getTokenizer();
        List<Integer> promptIds = new ArrayList<>();
        for (int id : Qwen4Tokenizer.ROLE_SYSTEM) promptIds.add(id);
        promptIds.addAll(tok.encode("You are QAI, a concise voice assistant answering on a Wear OS watch via "
                + deviceLabel + ". Keep replies short and natural for speech.\n" + DeviceToolExecutor.SYSTEM_TOOLS_PROMPT));
        promptIds.add(Qwen4Tokenizer.IM_END);
        promptIds.add(Qwen4Tokenizer.NL);
        for (int id : Qwen4Tokenizer.ROLE_USER) promptIds.add(id);
        promptIds.addAll(tok.encode(prompt));
        promptIds.add(Qwen4Tokenizer.IM_END);
        promptIds.add(Qwen4Tokenizer.NL);
        for (int id : Qwen4Tokenizer.ROLE_ASSIST) promptIds.add(id);

        final String[] finalText = new String[] { "" };
        final Qwen4Runtime.GenStats[] finalStats = new Qwen4Runtime.GenStats[1];
        final String[] errMsg = new String[] { null };

        synchronized (runtime) {
            runtime.generate(promptIds, 180, new Qwen4Runtime.StreamListener() {
                @Override public void onPrefill(int p, int r, double s) {}
                @Override public void onTextUpdate(String t) {}
                @Override public void onDone(String t, List<Integer> ids, Qwen4Runtime.GenStats st) {
                    finalText[0] = t;
                    finalStats[0] = st;
                }
                @Override public void onError(String m) { errMsg[0] = m; }
            });
        }

        if (errMsg[0] != null) {
            sendJson(out, 500, "{\"error\":{\"message\":" + JSONObject.quote(errMsg[0]) + "}}");
            return;
        }

        String toolExecuted = "";
        String toolSummary = "";
        String reply = finalText[0].trim();

        if (execTools && appContext != null) {
            DeviceToolExecutor.ToolResult tr = DeviceToolExecutor.tryExecuteModelToolCall(appContext, reply);
            if (tr.matched) {
                toolExecuted = tr.toolName;
                toolSummary = tr.summary;
                reply = tr.summary;
            }
        }

        JSONObject resp = new JSONObject();
        resp.put("reply", reply);
        resp.put("tool_executed", toolExecuted);
        resp.put("tool_result", toolSummary);
        resp.put("device", deviceLabel);
        resp.put("tok_per_sec", finalStats[0] != null ? Math.round(finalStats[0].tokPerSec() * 10.0) / 10.0 : 0);
        sendJson(out, 200, resp.toString());
    }

    private void handleImageGeneration(OutputStream out, String bodyStr) throws Exception {
        File modelFile = ImageGenRuntime.findInstalledModel(imageRuntime.getSelectedModelKey());
        if (modelFile == null) {
            sendJson(out, 503,
                    "{\"error\":{\"message\":\"No image generation model installed. Open the Img tab in the app to download SDXS-512 or SD-Turbo.\"}}");
            return;
        }

        JSONObject req;
        try {
            req = new JSONObject(bodyStr);
        } catch (Exception e) {
            sendJson(out, 400, "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }

        String prompt = req.optString("prompt", "").trim();
        if (prompt.isEmpty()) {
            sendJson(out, 400, "{\"error\":{\"message\":\"'prompt' is required\"}}");
            return;
        }

        int width = 512, height = 512;
        String size = req.optString("size", "512x512");
        if (size.contains("x")) {
            try {
                String[] wh = size.split("x");
                width = Math.max(256, Math.min(768, Integer.parseInt(wh[0].trim())));
                height = Math.max(256, Math.min(768, Integer.parseInt(wh[1].trim())));
            } catch (Exception ignored) {}
        }
        int steps = req.optInt("steps", 0);

        final File[] outFile = new File[1];
        final String[] errMsg = new String[1];

        synchronized (imageRuntime) {
            imageRuntime.generate(appContext, modelFile, prompt, width, height, steps,
                    new ImageGenRuntime.GenListener() {
                        @Override public void onProgress(String statusLine) {}
                        @Override public void onComplete(File f, double elapsed, int s, int w, int h) { outFile[0] = f; }
                        @Override public void onError(String message) { errMsg[0] = message; }
                    });
        }

        if (errMsg[0] != null || outFile[0] == null) {
            sendJson(out, 500, "{\"error\":{\"message\":" + JSONObject.quote(errMsg[0] != null ? errMsg[0] : "Generation failed") + "}}");
            return;
        }

        byte[] pngBytes;
        try (FileInputStream fis = new FileInputStream(outFile[0]);
             ByteArrayOutputStream bos = new ByteArrayOutputStream((int) outFile[0].length())) {
            byte[] buf = new byte[32768];
            int n;
            while ((n = fis.read(buf)) > 0) bos.write(buf, 0, n);
            pngBytes = bos.toByteArray();
        }

        JSONObject item = new JSONObject();
        item.put("b64_json", Base64.encodeToString(pngBytes, Base64.NO_WRAP));
        item.put("revised_prompt", prompt);

        JSONArray data = new JSONArray();
        data.put(item);

        JSONObject resp = new JSONObject();
        resp.put("created", System.currentTimeMillis() / 1000L);
        resp.put("data", data);
        sendJson(out, 200, resp.toString());
    }

    private void handleChatCompletions(OutputStream out, String bodyStr) throws Exception {
        if (!runtime.isReady()) {
            sendJson(out, 503,
                    "{\"error\":{\"message\":\"Qwen4-35B-A3B is not loaded yet. Tap 'Load Qwen4-35B-A3B' in the app first.\"}}");
            return;
        }

        JSONObject req;
        try {
            req = new JSONObject(bodyStr);
        } catch (Exception e) {
            sendJson(out, 400, "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }

        String reqModel = req.optString("model", MODEL_ID);
        int maxTokens = req.optInt("max_tokens", 512);
        if (maxTokens < 1) maxTokens = 1;
        if (maxTokens > 2048) maxTokens = 2048;
        boolean stream = req.optBoolean("stream", false);

        JSONArray messages = req.optJSONArray("messages");
        if (messages == null || messages.length() == 0) {
            sendJson(out, 400, "{\"error\":{\"message\":\"'messages' array is required\"}}");
            return;
        }

        Qwen4Tokenizer tok = runtime.getTokenizer();
        List<Integer> promptIds = new ArrayList<>();
        List<Qwen4VisionRuntime.ImageEmbedding> attachedImages = new ArrayList<>();
        File packDir = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).dir;

        for (int i = 0; i < messages.length(); i++) {
            JSONObject msg = messages.getJSONObject(i);
            String role = msg.optString("role", "user");
            if ("system".equals(role)) {
                for (int id : Qwen4Tokenizer.ROLE_SYSTEM) promptIds.add(id);
            } else if ("assistant".equals(role)) {
                for (int id : Qwen4Tokenizer.ROLE_ASSIST) promptIds.add(id);
            } else {
                for (int id : Qwen4Tokenizer.ROLE_USER) promptIds.add(id);
            }

            Object rawContent = msg.opt("content");
            if (rawContent instanceof JSONArray && appContext != null) {
                JSONArray parts = (JSONArray) rawContent;
                for (int pIdx = 0; pIdx < parts.length(); pIdx++) {
                    JSONObject part = parts.getJSONObject(pIdx);
                    String type = part.optString("type", "text");
                    if ("image_url".equals(type)) {
                        JSONObject imgObj = part.optJSONObject("image_url");
                        String dataUrl = (imgObj != null) ? imgObj.optString("url", "") : "";
                        if (dataUrl.startsWith("data:image/") && dataUrl.contains("base64,")) {
                            String b64 = dataUrl.substring(dataUrl.indexOf("base64,") + 7);
                            byte[] imgBytes = Base64.decode(b64, Base64.DEFAULT);
                            File tmpDir = new File(appContext.getCacheDir(), "qai_vision_api");
                            if (!tmpDir.exists()) tmpDir.mkdirs();
                            File tmpImg = new File(tmpDir, "api_" + System.currentTimeMillis() + "_" + pIdx + ".jpg");
                            try (FileOutputStream fos = new FileOutputStream(tmpImg)) {
                                fos.write(imgBytes);
                            }
                            File prepared = Qwen4VisionRuntime.prepareImageFile(appContext, tmpImg);
                            Qwen4VisionRuntime.ImageEmbedding emb = Qwen4VisionRuntime.encodeImage(
                                    appContext, packDir, prepared, Qwen4VisionRuntime.DEFAULT_MAX_TOKENS);
                            Qwen4VisionRuntime.appendImageTokens(promptIds, emb);
                            attachedImages.add(emb);
                        }
                    } else {
                        String textPart = part.optString("text", "");
                        if (!textPart.isEmpty()) promptIds.addAll(tok.encode(textPart));
                    }
                }
            } else {
                String content = msg.optString("content", "");
                promptIds.addAll(tok.encode(content));
            }
            promptIds.add(Qwen4Tokenizer.IM_END);
            promptIds.add(Qwen4Tokenizer.NL);
        }
        for (int id : Qwen4Tokenizer.ROLE_ASSIST) promptIds.add(id);

        final String compId = "chatcmpl-" + System.currentTimeMillis();
        final long created = System.currentTimeMillis() / 1000L;

        synchronized (runtime) {
            if (stream) {
                String hdr = "HTTP/1.1 200 OK\r\n"
                        + corsHeaders()
                        + "Content-Type: text/event-stream; charset=utf-8\r\n"
                        + "Cache-Control: no-cache\r\n"
                        + "Connection: close\r\n\r\n";
                out.write(hdr.getBytes(StandardCharsets.UTF_8));
                out.flush();

                final String[] prevText = new String[] { "" };
                runtime.generateWithImages(promptIds, attachedImages, maxTokens, new Qwen4Runtime.StreamListener() {
                    @Override
                    public void onPrefill(int promptTokens, int reusedTokens, double prefillSec) {}

                    @Override
                    public void onTextUpdate(String fullAssistantText) {
                        if (fullAssistantText.length() > prevText[0].length()) {
                            String delta = fullAssistantText.substring(prevText[0].length());
                            prevText[0] = fullAssistantText;
                            try {
                                writeSseChunk(out, compId, created, reqModel, delta, null);
                            } catch (Exception ignored) {}
                        }
                    }

                    @Override
                    public void onDone(String fullAssistantText, List<Integer> generatedIds, Qwen4Runtime.GenStats stats) {
                        try {
                            if (fullAssistantText.length() > prevText[0].length()) {
                                writeSseChunk(out, compId, created, reqModel,
                                        fullAssistantText.substring(prevText[0].length()), null);
                            }
                            writeSseChunk(out, compId, created, reqModel, null, "stop");
                            out.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
                            out.flush();
                        } catch (Exception ignored) {}
                    }

                    @Override
                    public void onError(String message) {
                        try {
                            writeSseChunk(out, compId, created, reqModel, "\n[Error: " + message + "]", "stop");
                            out.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
                            out.flush();
                        } catch (Exception ignored) {}
                    }
                });
            } else {
                final String[] finalText = new String[] { "" };
                final Qwen4Runtime.GenStats[] finalStats = new Qwen4Runtime.GenStats[1];
                final String[] errMsg = new String[] { null };

                runtime.generateWithImages(promptIds, attachedImages, maxTokens, new Qwen4Runtime.StreamListener() {
                    @Override
                    public void onPrefill(int promptTokens, int reusedTokens, double prefillSec) {}

                    @Override
                    public void onTextUpdate(String fullAssistantText) {}

                    @Override
                    public void onDone(String fullAssistantText, List<Integer> generatedIds, Qwen4Runtime.GenStats stats) {
                        finalText[0] = fullAssistantText;
                        finalStats[0] = stats;
                    }

                    @Override
                    public void onError(String message) {
                        errMsg[0] = message;
                    }
                });

                if (errMsg[0] != null) {
                    sendJson(out, 500, "{\"error\":{\"message\":" + JSONObject.quote(errMsg[0]) + "}}");
                    return;
                }

                JSONObject msg = new JSONObject();
                msg.put("role", "assistant");
                msg.put("content", finalText[0]);

                JSONObject choice = new JSONObject();
                choice.put("index", 0);
                choice.put("message", msg);
                choice.put("finish_reason", "stop");

                JSONArray choices = new JSONArray();
                choices.put(choice);

                JSONObject usage = new JSONObject();
                int pTok = (finalStats[0] != null) ? finalStats[0].promptTokens : promptIds.size();
                int cTok = (finalStats[0] != null) ? finalStats[0].generatedTokens : 0;
                usage.put("prompt_tokens", pTok);
                usage.put("completion_tokens", cTok);
                usage.put("total_tokens", pTok + cTok);

                JSONObject resp = new JSONObject();
                resp.put("id", compId);
                resp.put("object", "chat.completion");
                resp.put("created", created);
                resp.put("model", reqModel);
                resp.put("choices", choices);
                resp.put("usage", usage);

                sendJson(out, 200, resp.toString());
            }
        }
    }

    private void writeSseChunk(OutputStream out, String id, long created, String model,
                               String contentDelta, String finishReason) throws Exception {
        JSONObject delta = new JSONObject();
        if (contentDelta != null) delta.put("content", contentDelta);

        JSONObject choice = new JSONObject();
        choice.put("index", 0);
        choice.put("delta", delta);
        choice.put("finish_reason", finishReason != null ? finishReason : JSONObject.NULL);

        JSONArray choices = new JSONArray();
        choices.put(choice);

        JSONObject chunk = new JSONObject();
        chunk.put("id", id);
        chunk.put("object", "chat.completion.chunk");
        chunk.put("created", created);
        chunk.put("model", model);
        chunk.put("choices", choices);

        String payload = "data: " + chunk.toString() + "\n\n";
        out.write(payload.getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private void sendJson(OutputStream out, int code, String json) throws Exception {
        byte[] body = json.getBytes(StandardCharsets.UTF_8);
        String statusText = (code == 200) ? "OK"
                : (code == 400) ? "Bad Request"
                : (code == 401) ? "Unauthorized"
                : (code == 404) ? "Not Found"
                : (code == 503) ? "Service Unavailable" : "Error";
        String hdr = "HTTP/1.1 " + code + " " + statusText + "\r\n"
                + corsHeaders()
                + "Content-Type: application/json; charset=utf-8\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "Connection: close\r\n\r\n";
        out.write(hdr.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
    }

    private String corsHeaders() {
        return "Access-Control-Allow-Origin: *\r\n"
                + "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
                + "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    }
}

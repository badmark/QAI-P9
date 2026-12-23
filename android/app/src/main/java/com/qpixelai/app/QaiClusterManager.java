package com.qpixelai.app;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Lightweight local device-cluster coordinator for pairing QAI phones
 * (Pixel 11 Pro, Pixel 9 Pro, Galaxy S25) over Wi-Fi, hotspot, USB tether, or Tailscale.
 *
 * Capabilities:
 *   - Auto-discovery of sibling QAI nodes via Android NSD (_qai._tcp.)
 *   - Persistent manual peer list (host:port + optional API key)
 *   - Live health, RAM, hot-expert, and tok/s telemetry via GET /v1/cluster/status
 *   - Cluster memory & expert-shard pool planning (e.g. P11 16GB + P9 16GB = 32GB pool)
 *   - Transparent inference offload to the fastest idle peer via POST /v1/cluster/infer
 */
public class QaiClusterManager {
    public static final String PREF_PEERS = "cluster_peers_json";
    public static final String PREF_OFFLOAD = "cluster_offload_enabled";
    public static final String PREF_ROLE = "cluster_role";
    public static final String PREF_NODE_ID = "cluster_node_id";

    public static class Peer {
        public final String host;
        public final int port;
        public String apiKey;
        public String deviceName = "QAI Node";
        public String nodeId = "";
        public String role = "worker";
        public boolean online = false;
        public boolean modelLoaded = false;
        public boolean busy = false;
        public double ramTotalGb = 0.0;
        public double ramFreeGb = 0.0;
        public int hotExperts = 0;
        public double tokPerSec = 0.0;
        public long rttMs = -1;
        public long lastSeenMs = 0;
        public int requestsHandled = 0;
        public int tokensGenerated = 0;
        public String lastError = "";

        public Peer(String host, int port, String apiKey) {
            this.host = host.trim();
            this.port = port;
            this.apiKey = (apiKey != null) ? apiKey.trim() : "";
        }

        public String key() {
            return host + ":" + port;
        }
    }

    public static class ClusterPlan {
        public int totalNodes;
        public int onlineNodes;
        public int loadedNodes;
        public double combinedRamGb;
        public double combinedFreeRamGb;
        public int combinedHotExperts;
        public boolean allExpertsResident;
        public String summary;
    }

    public static class RemoteReply {
        public final boolean ok;
        public final String reply;
        public final String deviceName;
        public final double tokPerSec;
        public final int generatedTokens;
        public final long rttMs;
        public final String error;

        public RemoteReply(boolean ok, String reply, String deviceName,
                           double tokPerSec, int generatedTokens, long rttMs, String error) {
            this.ok = ok;
            this.reply = reply;
            this.deviceName = deviceName;
            this.tokPerSec = tokPerSec;
            this.generatedTokens = generatedTokens;
            this.rttMs = rttMs;
            this.error = error;
        }
    }

    public interface PeerChangeListener {
        void onPeersUpdated();
    }

    private final Context appContext;
    private final String localDeviceLabel;
    private final CopyOnWriteArrayList<Peer> peers = new CopyOnWriteArrayList<>();
    private final ExecutorService pool = Executors.newCachedThreadPool();
    private volatile boolean discovering = false;
    private volatile int localPort = 8080;
    private volatile int localRequests = 0;
    private volatile int localTokens = 0;
    private volatile int rrCounter = 0;
    private final String localNodeId;
    private NsdManager nsd;
    private NsdManager.DiscoveryListener discListener;
    private PeerChangeListener listener;

    public String getLocalNodeId() {
        return localNodeId;
    }

    public void recordLocalGeneration(int generatedTokens) {
        if (generatedTokens > 0) {
            localRequests++;
            localTokens += generatedTokens;
            notifyChanged();
        }
    }

    public int getLocalRequests() {
        return localRequests;
    }

    public int getLocalTokens() {
        return localTokens;
    }

    public QaiClusterManager(Context appContext, String localDeviceLabel) {
        this.appContext = appContext;
        this.localDeviceLabel = localDeviceLabel;
        if (appContext != null) {
            SharedPreferences sp = appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE);
            String nid = sp.getString(PREF_NODE_ID, "");
            if (nid.isEmpty()) {
                nid = UUID.randomUUID().toString();
                sp.edit().putString(PREF_NODE_ID, nid).apply();
            }
            this.localNodeId = nid;
        } else {
            this.localNodeId = UUID.randomUUID().toString();
        }
        loadPeers();
        pruneSelfPeers();
    }

    public void setListener(PeerChangeListener listener) {
        this.listener = listener;
    }

    public void setLocalPort(int port) {
        this.localPort = port;
    }

    public List<Peer> getPeers() {
        return new ArrayList<>(peers);
    }

    public boolean isDiscovering() {
        return discovering;
    }

    public boolean isOffloadEnabled() {
        if (appContext == null) return true;
        return appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE)
                .getBoolean(PREF_OFFLOAD, true);
    }

    public void setOffloadEnabled(boolean enabled) {
        if (appContext == null) return;
        appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE)
                .edit().putBoolean(PREF_OFFLOAD, enabled).apply();
    }

    public String getLocalRole() {
        if (appContext == null) return "leader";
        return appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE)
                .getString(PREF_ROLE, "leader");
    }

    public void startDiscovery() {
        if (discovering || appContext == null) return;
        try {
            nsd = (NsdManager) appContext.getSystemService(Context.NSD_SERVICE);
            if (nsd == null) return;
            discListener = new NsdManager.DiscoveryListener() {
                @Override public void onDiscoveryStarted(String serviceType) { discovering = true; }
                @Override public void onDiscoveryStopped(String serviceType) { discovering = false; }
                @Override public void onStartDiscoveryFailed(String serviceType, int err) { discovering = false; }
                @Override public void onStopDiscoveryFailed(String serviceType, int err) { discovering = false; }
                @Override public void onServiceLost(NsdServiceInfo info) {}
                @Override public void onServiceFound(NsdServiceInfo info) {
                    if (info.getServiceType() == null || !info.getServiceType().contains("_qai")) return;
                    nsd.resolveService(info, new NsdManager.ResolveListener() {
                        @Override public void onResolveFailed(NsdServiceInfo s, int err) {}
                        @Override public void onServiceResolved(NsdServiceInfo s) {
                            if (s.getHost() == null) return;
                            String host = s.getHost().getHostAddress();
                            int port = s.getPort();
                            if (isSelf(host, port)) return;
                            addPeer(host, port, "");
                        }
                    });
                }
            };
            nsd.discoverServices("_qai._tcp.", NsdManager.PROTOCOL_DNS_SD, discListener);
            discovering = true;
        } catch (Exception ignored) {
            discovering = false;
        }
    }

    public void stopDiscovery() {
        discovering = false;
        try {
            if (nsd != null && discListener != null) nsd.stopServiceDiscovery(discListener);
        } catch (Exception ignored) {}
        discListener = null;
    }

    private boolean isSelf(String host, int port) {
        if (host == null) return true;
        if ("127.0.0.1".equals(host) || "localhost".equals(host)) return true;
        try {
            Enumeration<NetworkInterface> ifaces = NetworkInterface.getNetworkInterfaces();
            for (NetworkInterface nif : Collections.list(ifaces)) {
                for (InetAddress addr : Collections.list(nif.getInetAddresses())) {
                    if (addr instanceof Inet4Address && host.equals(addr.getHostAddress())) {
                        if (port == localPort) return true;
                    }
                }
            }
        } catch (Exception ignored) {}
        return false;
    }

    private void pruneSelfPeers() {
        boolean changed = false;
        for (Peer p : peers) {
            if (isSelf(p.host, p.port) || (!p.nodeId.isEmpty() && p.nodeId.equals(localNodeId))) {
                peers.remove(p);
                changed = true;
            }
        }
        if (changed) {
            savePeers();
            notifyChanged();
        }
    }

    public Peer addPeer(String host, int port, String apiKey) {
        if (host == null || host.trim().isEmpty() || port <= 0 || port >= 65536) return null;
        String cleanHost = host.trim();
        for (Peer existing : peers) {
            if (existing.host.equals(cleanHost) && existing.port == port) {
                if (apiKey != null && !apiKey.trim().isEmpty()) existing.apiKey = apiKey.trim();
                savePeers();
                refreshPeerAsync(existing);
                return existing;
            }
        }
        Peer p = new Peer(cleanHost, port, apiKey);
        peers.add(p);
        savePeers();
        notifyChanged();
        refreshPeerAsync(p);
        return p;
    }

    public void removePeer(String key) {
        for (Peer p : peers) {
            if (p.key().equals(key)) {
                peers.remove(p);
                savePeers();
                notifyChanged();
                return;
            }
        }
    }

    public void refreshAllPeersAsync() {
        for (Peer p : peers) refreshPeerAsync(p);
    }

    public void refreshPeerAsync(Peer peer) {
        pool.execute(() -> {
            refreshPeerBlocking(peer);
            notifyChanged();
        });
    }

    public boolean refreshPeerBlocking(Peer peer) {
        long t0 = System.currentTimeMillis();
        HttpURLConnection conn = null;
        try {
            URL url = new URL("http://" + peer.host + ":" + peer.port + "/v1/cluster/status");
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(3500);
            conn.setReadTimeout(4500);
            if (peer.apiKey != null && !peer.apiKey.isEmpty()) {
                conn.setRequestProperty("Authorization", "Bearer " + peer.apiKey);
            }
            int code = conn.getResponseCode();
            long rtt = System.currentTimeMillis() - t0;
            if (code >= 200 && code < 300) {
                String body = readStream(conn.getInputStream());
                JSONObject j = new JSONObject(body);
                String remoteNodeId = j.optString("node_id", "");
                if (!remoteNodeId.isEmpty() && remoteNodeId.equals(localNodeId)) {
                    /* Discovered ourselves on another interface (e.g. VPN/Tailscale/cellular) — remove */
                    peers.remove(peer);
                    savePeers();
                    return false;
                }
                peer.nodeId = remoteNodeId;
                peer.online = true;
                peer.lastError = "";
                peer.rttMs = rtt;
                peer.lastSeenMs = System.currentTimeMillis();
                peer.deviceName = j.optString("device", peer.host);
                peer.role = j.optString("cluster_role", "worker");
                peer.modelLoaded = j.optBoolean("model_loaded", false);
                peer.busy = j.optBoolean("busy", false);
                peer.ramTotalGb = j.optDouble("ram_total_gb", 0.0);
                peer.ramFreeGb = j.optDouble("ram_free_gb", 0.0);
                peer.hotExperts = j.optInt("hot_experts", 0);
                peer.tokPerSec = j.optDouble("tok_per_sec", 0.0);
                return true;
            }
            peer.lastError = "HTTP " + code;
        } catch (Exception e) {
            peer.lastError = (e.getMessage() != null && !e.getMessage().isEmpty())
                    ? e.getMessage() : e.getClass().getSimpleName();
        } finally {
            if (conn != null) conn.disconnect();
        }
        peer.online = false;
        peer.rttMs = -1;
        return false;
    }

    /**
     * Selects a remote peer when cluster spreading/offloading is enabled:
     *   - If local model is NOT loaded, routes to any online idle peer with model loaded.
     *   - If local model IS loaded and offload/spread is ON, alternates (round-robin)
     *     between local and online loaded idle peers so work visibly distributes across the cluster.
     */
    public Peer pickBestRemotePeer(boolean localReady, double localTokPerSec, boolean localBusy) {
        if (!isOffloadEnabled()) return null;
        List<Peer> readyPeers = new ArrayList<>();
        for (Peer p : peers) {
            if (!p.online || !p.modelLoaded || p.busy) continue;
            if (isSelf(p.host, p.port) || (!p.nodeId.isEmpty() && p.nodeId.equals(localNodeId))) continue;
            readyPeers.add(p);
        }
        if (readyPeers.isEmpty()) return null;
        if (!localReady || localBusy) {
            return readyPeers.get(0);
        }
        /* Round-robin across local + all loaded remote peers */
        int slot = (rrCounter++) % (1 + readyPeers.size());
        if (slot == 0) return null; /* run locally this turn */
        return readyPeers.get(slot - 1);
    }

    public RemoteReply inferOnPeer(Peer peer, String systemPrompt, String prompt, int maxTokens) {
        long t0 = System.currentTimeMillis();
        HttpURLConnection conn = null;
        try {
            URL url = new URL("http://" + peer.host + ":" + peer.port + "/v1/cluster/infer");
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("POST");
            conn.setDoOutput(true);
            conn.setConnectTimeout(4000);
            conn.setReadTimeout(120000);
            conn.setRequestProperty("Content-Type", "application/json");
            if (peer.apiKey != null && !peer.apiKey.isEmpty()) {
                conn.setRequestProperty("Authorization", "Bearer " + peer.apiKey);
            }

            JSONObject req = new JSONObject();
            req.put("prompt", prompt);
            req.put("system_prompt", systemPrompt != null ? systemPrompt : "");
            req.put("max_tokens", maxTokens > 0 ? maxTokens : 512);
            byte[] payload = req.toString().getBytes(StandardCharsets.UTF_8);
            try (OutputStream os = conn.getOutputStream()) { os.write(payload); }

            int code = conn.getResponseCode();
            long rtt = System.currentTimeMillis() - t0;
            String body = readStream(code < 400 ? conn.getInputStream() : conn.getErrorStream());
            JSONObject resp = new JSONObject(body);
            if (code >= 200 && code < 300) {
                double tps = resp.optDouble("tok_per_sec", 0.0);
                int genToks = resp.optInt("generated_tokens", 0);
                if (tps > 0.0) peer.tokPerSec = tps;
                peer.requestsHandled++;
                peer.tokensGenerated += Math.max(0, genToks);
                peer.rttMs = rtt;
                notifyChanged();
                return new RemoteReply(true,
                        resp.optString("reply", ""),
                        resp.optString("device", peer.deviceName),
                        tps,
                        genToks,
                        rtt,
                        null);
            }
            return new RemoteReply(false, "", peer.deviceName, 0.0, 0, rtt,
                    resp.optString("error", "HTTP " + code));
        } catch (Exception e) {
            return new RemoteReply(false, "", peer.deviceName, 0.0, 0, -1, e.getMessage());
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    public ClusterPlan buildClusterPlan(boolean localReady, double localTotalRamGb,
                                        double localFreeRamGb, int localHotExperts) {
        ClusterPlan plan = new ClusterPlan();
        plan.totalNodes = 1 + peers.size();
        plan.onlineNodes = 1;
        plan.loadedNodes = localReady ? 1 : 0;
        plan.combinedRamGb = localTotalRamGb;
        plan.combinedFreeRamGb = localFreeRamGb;
        plan.combinedHotExperts = localHotExperts;

        for (Peer p : peers) {
            if (!p.online) continue;
            plan.onlineNodes++;
            if (p.modelLoaded) plan.loadedNodes++;
            plan.combinedRamGb += p.ramTotalGb;
            plan.combinedFreeRamGb += p.ramFreeGb;
            plan.combinedHotExperts += p.hotExperts;
        }
        if (plan.combinedHotExperts > 256) plan.combinedHotExperts = 256;
        plan.allExpertsResident = (plan.combinedHotExperts >= 256);

        plan.summary = String.format(Locale.US,
                "%d/%d online · %.0f GB pooled · %d/256 experts%s",
                plan.onlineNodes, plan.totalNodes, plan.combinedRamGb,
                plan.combinedHotExperts, plan.allExpertsResident ? " (FULL)" : "");
        return plan;
    }

    public String drawerSubtitle() {
        if (peers.isEmpty()) return "Pair P11 / P9 / S25 devices";
        int online = 0;
        for (Peer p : peers) if (p.online) online++;
        return String.format(Locale.US, "%d/%d peer%s online", online, peers.size(), peers.size() == 1 ? "" : "s");
    }

    private void loadPeers() {
        if (appContext == null) return;
        try {
            String raw = appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE)
                    .getString(PREF_PEERS, "[]");
            JSONArray arr = new JSONArray(raw);
            peers.clear();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                String h = o.optString("host", "").trim();
                int port = o.optInt("port", 8080);
                String key = o.optString("api_key", "");
                if (!h.isEmpty()) peers.add(new Peer(h, port, key));
            }
        } catch (Exception ignored) {}
    }

    private void savePeers() {
        if (appContext == null) return;
        try {
            JSONArray arr = new JSONArray();
            for (Peer p : peers) {
                JSONObject o = new JSONObject();
                o.put("host", p.host);
                o.put("port", p.port);
                o.put("api_key", p.apiKey);
                arr.put(o);
            }
            appContext.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE)
                    .edit().putString(PREF_PEERS, arr.toString()).apply();
        } catch (Exception ignored) {}
    }

    private void notifyChanged() {
        if (listener != null) listener.onPeersUpdated();
    }

    private static String readStream(InputStream in) throws Exception {
        if (in == null) return "";
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        return new String(bos.toByteArray(), StandardCharsets.UTF_8);
    }

    public void shutdown() {
        stopDiscovery();
        pool.shutdownNow();
    }
}

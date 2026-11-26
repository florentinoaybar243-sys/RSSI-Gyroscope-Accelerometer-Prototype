using System;
using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Numerics;
using System.Runtime.InteropServices;
using Raylib_cs;

namespace DualRFPreview
{
    internal static class Program
    {
        private const int UdpPort = 9055;
        private const int Bins = 64;
        private const int WaterfallRows = 64;

        private static readonly string[] GestureNames =
        {
            "IDLE", "TILT_LEFT", "TILT_RIGHT", "TILT_UP", "TILT_DOWN", "TWIST", "SHAKE"
        };

        private static void Main()
        {
            Raylib.SetConfigFlags(ConfigFlags.Msaa4xHint | ConfigFlags.VSyncHint);
            Raylib.InitWindow(1600, 900, "DualRF Native Telemetry Preview | UDP :9055");
            Raylib.SetTargetFPS(60);

            using var rx = new DualRFReceiver(UdpPort);

            var cam = new Camera3D
            {
                Position = new Vector3(0.0f, 3.2f, 6.4f),
                Target = new Vector3(0.0f, 0.2f, 0.0f),
                Up = new Vector3(0.0f, 1.0f, 0.0f),
                FovY = 42.0f,
                Projection = CameraProjection.Perspective
            };

            float[,] waterfall = new float[WaterfallRows, Bins];
            int wfWriteRow = 0;
            float[] rssiHistory = new float[160];
            int rssiCursor = 0;

            bool forceMouseMesh = false;
            bool selfTestMode = false;
            double lastPacketTime = -10.0;

            // Live or self-test state
            Vector3 gyro = Vector3.Zero;
            Vector3 accel = Vector3.Zero;
            float[] axes = new float[4];
            float[] gtAxes = new float[4];
            float[] csiMag = new float[Bins];
            float[] csiPhase = new float[Bins];
            float gateProb = 0.0f;
            float rssiVal = -70.0f;
            float latencyMs = 0.0f;
            int gestureId = 0;
            uint seq = 0;
            ushort flags = 0;
            int activeBins = Bins;

            while (!Raylib.WindowShouldClose())
            {
                if (Raylib.IsKeyPressed(KeyboardKey.M)) forceMouseMesh = !forceMouseMesh;
                if (Raylib.IsKeyPressed(KeyboardKey.T)) selfTestMode = !selfTestMode;
                if (Raylib.IsKeyPressed(KeyboardKey.C)) Array.Clear(waterfall, 0, waterfall.Length);

                bool gotUdp = rx.PollLatest();
                double now = Raylib.GetTime();

                if (gotUdp && !selfTestMode)
                {
                    lastPacketTime = now;
                    gyro = rx.VirtualGyro;
                    accel = rx.VirtualAccel;
                    Array.Copy(rx.Axes, axes, 4);
                    Array.Copy(rx.GtAxes, gtAxes, 4);
                    Array.Copy(rx.CsiMag, csiMag, Bins);
                    Array.Copy(rx.CsiPhase, csiPhase, Bins);
                    gateProb = rx.ActivityGateProb;
                    rssiVal = rx.RssiVal;
                    latencyMs = rx.LatencyMs;
                    gestureId = rx.GestureId;
                    seq = rx.Seq;
                    flags = rx.Flags;
                    activeBins = Math.Clamp((int)rx.NumBins, 2, Bins);

                    PushHistory(waterfall, ref wfWriteRow, csiMag, rssiHistory, ref rssiCursor, rssiVal);
                }
                else if (selfTestMode)
                {
                    float t = (float)now;
                    gyro = new Vector3(MathF.Sin(t * 1.7f) * 0.65f, MathF.Cos(t * 1.3f) * 0.75f, MathF.Sin(t * 0.8f) * 0.4f);
                    accel = new Vector3(MathF.Cos(t * 2.6f) * 1.1f, MathF.Sin(t * 2.1f) * 0.8f, MathF.Sin(t * 1.4f) * 0.6f);
                    axes[0] = MathF.Sin(t * 1.3f); axes[1] = MathF.Sin(t * 1.7f);
                    axes[2] = MathF.Cos(t * 1.1f); axes[3] = MathF.Sin(t * 0.9f);
                    gtAxes[0] = axes[0] * 0.9f; gtAxes[1] = axes[1] * 0.9f;
                    gateProb = 0.5f + 0.45f * MathF.Sin(t * 1.2f);
                    rssiVal = -62.0f + 14.0f * MathF.Sin(t * 1.5f);
                    latencyMs = 18.4f;
                    gestureId = gateProb > 0.45f ? 2 : 0;
                    activeBins = Bins;
                    for (int i = 0; i < Bins; i++)
                    {
                        float x = i / (float)Bins;
                        csiMag[i] = 0.25f + 0.7f * MathF.Exp(-MathF.Pow((x - (0.5f + 0.3f * MathF.Sin(t * 1.8f))) * 6.0f, 2));
                        csiPhase[i] = MathF.Sin(x * 12.0f - t * 6.0f) * (0.4f + 0.5f * gateProb);
                    }
                    PushHistory(waterfall, ref wfWriteRow, csiMag, rssiHistory, ref rssiCursor, rssiVal);
                }

                bool liveConnected = !selfTestMode && (now - lastPacketTime) < 1.5;
                bool isMouse = forceMouseMesh || ((flags & (1 << 3)) != 0);
                bool hasGt = !selfTestMode && ((flags & (1 << 4)) != 0);

                Raylib.BeginDrawing();
                Raylib.ClearBackground(new Color(12, 16, 24, 255));

                // --- LEFT HALF: 3D VIRTUAL GYRO / ACCEL & 3D SHADOW RIBBON ---
                Raylib.BeginScissorMode(20, 72, 860, 760);
                Raylib.DrawRectangle(20, 72, 860, 760, new Color(16, 21, 32, 255));
                Raylib.BeginMode3D(cam);

                Raylib.DrawGrid(12, 0.75f);

                // 3D Movement Shadow Ribbon behind the controller
                DrawShadowRibbon3D(csiMag, activeBins);

                // Ground-truth ghost wireframe (when available)
                if (hasGt || selfTestMode)
                {
                    var gtRot = Matrix4x4.CreateFromYawPitchRoll(gtAxes[2] * 0.6f, gtAxes[1] * 0.7f, -gtAxes[0] * 0.7f);
                    DrawDeviceWireframe(isMouse, gtRot, gtAxes, new Color(120, 150, 210, 95));
                }

                // Live RF-predicted 3D rig: match Gamepad ghost axis mapping 1-to-1; keep VirtualGyro for Mouse mode
                float dispPitch = isMouse ? gyro.X : axes[1] * 0.7f;
                float dispRoll = isMouse ? gyro.Y : -axes[0] * 0.7f;
                float dispYaw = isMouse ? gyro.Z : axes[2] * 0.6f;
                var rot = Matrix4x4.CreateFromYawPitchRoll(dispYaw, dispPitch, dispRoll);
                Color rigColor = gateProb >= 0.45f
                    ? new Color(45, 225, 165, 255)
                    : new Color(110, 145, 190, 255);
                DrawDeviceWireframe(isMouse, rot, axes, rigColor);

                // Virtual accelerometer impulse arrow
                Vector3 origin = new Vector3(0.0f, 0.8f, 0.0f);
                Vector3 tip = origin + accel * 0.9f;
                if (accel.Length() > 0.08f)
                {
                    Raylib.DrawCylinderEx(origin, tip, 0.045f, 0.015f, 8, new Color(245, 195, 45, 255));
                    Raylib.DrawSphere(tip, 0.07f, new Color(255, 120, 60, 255));
                }

                Raylib.EndMode3D();
                Raylib.EndScissorMode();
                Raylib.DrawRectangleLines(20, 72, 860, 760, new Color(55, 70, 95, 255));

                string meshLabel = isMouse ? "3D VIRTUAL GYRO: BLE MOUSE" : "3D VIRTUAL GYRO: GAMEPAD";
                Raylib.DrawText(meshLabel, 36, 86, 20, new Color(180, 225, 255, 255));
                Raylib.DrawText($"PITCH {dispPitch:F2}  ROLL {dispRoll:F2}  YAW {dispYaw:F2} rad", 36, 112, 16, new Color(150, 170, 195, 255));
                Raylib.DrawText($"AXES [{axes[0]:+0.00;-0.00}, {axes[1]:+0.00;-0.00}, {axes[2]:+0.00;-0.00}, {axes[3]:+0.00;-0.00}]", 36, 804, 16, new Color(180, 210, 235, 255));

                // --- RIGHT TOP: CSI MOVEMENT SHADOWS WATERFALL ---
                DrawWaterfallPanel(900, 72, 680, 320, waterfall, wfWriteRow, activeBins);

                // --- RIGHT MIDDLE: RF WAVE OSCILLOSCOPE (CSI PHASE / BLE WAVE) ---
                DrawWavePanel(900, 410, 680, 210, csiPhase, activeBins, rssiHistory, rssiCursor, rssiVal);

                // --- RIGHT BOTTOM: GATE, GESTURE & LINK STATUS ---
                DrawStatusPanel(900, 638, 680, 194, gateProb, gestureId, rssiVal, rx.TxPowerLevel, rx.LinkQuality, latencyMs, flags, liveConnected, selfTestMode);

                // --- TOP BAR ---
                string header = selfTestMode
                    ? "DUALRF NATIVE PREVIEW | [SELF-TEST WAVE ACTIVE]  |  [T] Live UDP  [M] Gamepad/Mouse  [C] Clear"
                    : (liveConnected
                        ? $"DUALRF NATIVE PREVIEW | LIVE UDP :{UdpPort} (SEQ {seq})  |  [M] Gamepad/Mouse  [T] Self-Test  [C] Clear"
                        : $"DUALRF NATIVE PREVIEW | WAITING FOR UDP ON 127.0.0.1:{UdpPort}  |  Press [T] for Self-Test  [M] Mesh");
                Color hdrColor = liveConnected ? new Color(60, 235, 175, 255) : (selfTestMode ? new Color(245, 195, 45, 255) : Color.RayWhite);
                Raylib.DrawText(header, 22, 24, 22, hdrColor);

                Raylib.EndDrawing();
            }

            Raylib.CloseWindow();
        }

        private static void PushHistory(float[,] waterfall, ref int wfRow, float[] mag, float[] rssiHist, ref int rssiCur, float rssi)
        {
            for (int i = 0; i < Bins; i++)
                waterfall[wfRow, i] = Math.Clamp(mag[i], 0.0f, 1.0f);
            wfRow = (wfRow + 1) % WaterfallRows;

            rssiHist[rssiCur] = rssi;
            rssiCur = (rssiCur + 1) % rssiHist.Length;
        }

        private static void DrawShadowRibbon3D(float[] mag, int bins)
        {
            float width = 6.0f;
            float zPos = -2.2f;
            for (int i = 0; i < bins; i++)
            {
                float x = -width * 0.5f + width * (i / (float)(bins - 1));
                float h = Math.Clamp(mag[i], 0.0f, 1.0f) * 2.2f;
                Color c = HeatColor(mag[i], 190);
                Raylib.DrawLine3D(new Vector3(x, 0.0f, zPos), new Vector3(x, h, zPos), c);
                if (i > 0)
                {
                    float px = -width * 0.5f + width * ((i - 1) / (float)(bins - 1));
                    float ph = Math.Clamp(mag[i - 1], 0.0f, 1.0f) * 2.2f;
                    Raylib.DrawLine3D(new Vector3(px, ph, zPos), new Vector3(x, h, zPos), new Color(255, 230, 140, 210));
                }
            }
        }

        private static void DrawDeviceWireframe(bool isMouse, Matrix4x4 rot, float[] axes, Color col)
        {
            Vector3 center = new Vector3(0.0f, 0.8f, 0.0f);

            if (!isMouse)
            {
                // Gamepad body + left/right grips
                DrawTransformedBox(center, Vector3.Zero, new Vector3(2.4f, 0.35f, 1.25f), rot, col);
                DrawTransformedBox(center, new Vector3(-0.95f, -0.15f, 0.72f), new Vector3(0.55f, 0.32f, 0.75f), rot, col);
                DrawTransformedBox(center, new Vector3(0.95f, -0.15f, 0.72f), new Vector3(0.55f, 0.32f, 0.75f), rot, col);

                // Animated left & right thumbsticks
                Vector3 lBase = center + Vector3.Transform(new Vector3(-0.55f, 0.18f, 0.05f), rot);
                Vector3 lTip = center + Vector3.Transform(new Vector3(-0.55f + axes[0] * 0.25f, 0.50f, 0.05f + axes[1] * 0.25f), rot);
                Raylib.DrawLine3D(lBase, lTip, new Color(255, 220, 90, 255));
                Raylib.DrawSphere(lTip, 0.07f, new Color(255, 220, 90, 255));

                Vector3 rBase = center + Vector3.Transform(new Vector3(0.55f, 0.18f, 0.05f), rot);
                Vector3 rTip = center + Vector3.Transform(new Vector3(0.55f + axes[2] * 0.25f, 0.50f, 0.05f + axes[3] * 0.25f), rot);
                Raylib.DrawLine3D(rBase, rTip, new Color(100, 220, 255, 255));
                Raylib.DrawSphere(rTip, 0.07f, new Color(100, 220, 255, 255));
            }
            else
            {
                // BLE Mouse shell + scroll wheel + front indicator
                DrawTransformedBox(center, Vector3.Zero, new Vector3(1.15f, 0.45f, 1.85f), rot, col);
                DrawTransformedBox(center, new Vector3(0.0f, 0.24f, -0.45f), new Vector3(0.18f, 0.14f, 0.38f), rot, new Color(245, 195, 45, 255));
                Vector3 nose = center + Vector3.Transform(new Vector3(0.0f, 0.0f, -1.15f), rot);
                Raylib.DrawSphere(nose, 0.07f, new Color(255, 120, 90, 255));
            }
        }

        private static void DrawTransformedBox(Vector3 origin, Vector3 localOffset, Vector3 size, Matrix4x4 rot, Color col)
        {
            Vector3 h = size * 0.5f;
            ReadOnlySpan<Vector3> corners = stackalloc Vector3[8]
            {
                new(-h.X, -h.Y, -h.Z), new(h.X, -h.Y, -h.Z), new(h.X,  h.Y, -h.Z), new(-h.X,  h.Y, -h.Z),
                new(-h.X, -h.Y,  h.Z), new(h.X, -h.Y,  h.Z), new(h.X,  h.Y,  h.Z), new(-h.X,  h.Y,  h.Z)
            };
            Span<Vector3> w = stackalloc Vector3[8];
            for (int i = 0; i < 8; i++)
                w[i] = origin + Vector3.Transform(localOffset + corners[i], rot);

            int[] edges = { 0,1, 1,2, 2,3, 3,0, 4,5, 5,6, 6,7, 7,4, 0,4, 1,5, 2,6, 3,7 };
            for (int e = 0; e < edges.Length; e += 2)
                Raylib.DrawLine3D(w[edges[e]], w[edges[e + 1]], col);
        }

        private static void DrawWaterfallPanel(int x, int y, int w, int h, float[,] wf, int writeRow, int bins)
        {
            Raylib.DrawRectangle(x, y, w, h, new Color(16, 21, 32, 255));
            Raylib.DrawRectangleLines(x, y, w, h, new Color(55, 70, 95, 255));
            Raylib.DrawText("CSI MOVEMENT SHADOWS WATERFALL (NEWEST AT BOTTOM)", x + 14, y + 10, 16, new Color(180, 225, 255, 255));

            int gx = x + 14, gy = y + 36, gw = w - 28, gh = h - 48;
            float cellW = gw / (float)bins;
            float cellH = gh / (float)WaterfallRows;

            for (int r = 0; r < WaterfallRows; r++)
            {
                int srcRow = (writeRow + r) % WaterfallRows;
                int py = gy + (int)(r * cellH);
                int ch = Math.Max(1, (int)MathF.Ceiling(cellH));
                for (int c = 0; c < bins; c++)
                {
                    float v = wf[srcRow, c];
                    if (v < 0.03f) continue;
                    int px = gx + (int)(c * cellW);
                    int cw = Math.Max(1, (int)MathF.Ceiling(cellW));
                    Raylib.DrawRectangle(px, py, cw, ch, HeatColor(v, 240));
                }
            }
        }

        private static void DrawWavePanel(int x, int y, int w, int h, float[] phase, int bins, float[] rssiHist, int rssiCur, float rssiNow)
        {
            Raylib.DrawRectangle(x, y, w, h, new Color(16, 21, 32, 255));
            Raylib.DrawRectangleLines(x, y, w, h, new Color(55, 70, 95, 255));
            Raylib.DrawText($"RF WAVE OSCILLOSCOPE  |  CYAN: CSI/BLE WAVE   GOLD: RSSI ({rssiNow:F1})", x + 14, y + 10, 16, new Color(180, 225, 255, 255));

            int gx = x + 14, gy = y + 38, gw = w - 28, gh = h - 50;
            int midY = gy + gh / 2;
            Raylib.DrawLine(gx, midY, gx + gw, midY, new Color(40, 52, 72, 255));

            // CSI / BLE wave trace
            for (int i = 1; i < bins; i++)
            {
                Vector2 p0 = new(gx + (i - 1) * (gw / (float)(bins - 1)), midY - Math.Clamp(phase[i - 1], -1.5f, 1.5f) * (gh * 0.30f));
                Vector2 p1 = new(gx + i * (gw / (float)(bins - 1)), midY - Math.Clamp(phase[i], -1.5f, 1.5f) * (gh * 0.30f));
                Raylib.DrawLineEx(p0, p1, 2.2f, new Color(50, 225, 195, 255));
            }

            // Rolling RSSI history trace (maps -95..-35 dBm or GRPR -25..10 cleanly)
            bool looksLikeDba = rssiNow < -20.0f;
            float rMin = looksLikeDba ? -95.0f : -25.0f;
            float rMax = looksLikeDba ? -35.0f : 10.0f;
            for (int i = 1; i < rssiHist.Length; i++)
            {
                float v0 = Math.Clamp((rssiHist[(rssiCur + i - 1) % rssiHist.Length] - rMin) / (rMax - rMin), 0.0f, 1.0f);
                float v1 = Math.Clamp((rssiHist[(rssiCur + i) % rssiHist.Length] - rMin) / (rMax - rMin), 0.0f, 1.0f);
                Vector2 p0 = new(gx + (i - 1) * (gw / (float)(rssiHist.Length - 1)), gy + gh - v0 * gh);
                Vector2 p1 = new(gx + i * (gw / (float)(rssiHist.Length - 1)), gy + gh - v1 * gh);
                Raylib.DrawLineEx(p0, p1, 2.0f, new Color(245, 195, 45, 220));
            }
        }

        private static void DrawStatusPanel(
            int x, int y, int w, int h, float gate, int gestureId, float rssi,
            sbyte tpl, byte lq, float latMs, ushort flags, bool live, bool selfTest)
        {
            Raylib.DrawRectangle(x, y, w, h, new Color(16, 21, 32, 255));
            Raylib.DrawRectangleLines(x, y, w, h, new Color(55, 70, 95, 255));

            // Activity gate bar
            Raylib.DrawText($"ACTIVITY GATE: {gate:P0}", x + 16, y + 16, 18, Color.RayWhite);
            int bx = x + 16, by = y + 44, bw = w - 32, bh = 22;
            Raylib.DrawRectangle(bx, by, bw, bh, new Color(10, 13, 20, 255));
            Color gCol = gate >= 0.45f ? new Color(45, 220, 155, 255) : new Color(90, 120, 160, 255);
            Raylib.DrawRectangle(bx + 2, by + 2, (int)((bw - 4) * Math.Clamp(gate, 0.0f, 1.0f)), bh - 4, gCol);
            int threshX = bx + (int)(bw * 0.45f);
            Raylib.DrawLine(threshX, by - 3, threshX, by + bh + 3, new Color(255, 210, 90, 255));

            string gName = (gestureId >= 0 && gestureId < GestureNames.Length) ? GestureNames[gestureId] : $"ID_{gestureId}";
            Raylib.DrawText($"GESTURE: {gName}", x + 16, y + 84, 24, new Color(245, 195, 45, 255));

            bool grprClamped = (flags & (1 << 1)) != 0;
            bool sniffStale = (flags & (1 << 2)) != 0;
            string linkLine = $"RSSI: {rssi:F1}  |  TPL: {tpl} dBm  |  LQ: {lq}/255  |  LATENCY: {latMs:F1} ms";
            Raylib.DrawText(linkLine, x + 16, y + 124, 18, new Color(185, 215, 240, 255));

            string badges = $"MODE: {(selfTest ? "SELF-TEST" : (live ? "LIVE UDP" : "IDLE"))}   " +
                            $"GRPR_CLAMP: {(grprClamped ? "YES" : "NO")}   " +
                            $"SNIFF_STALE: {(sniffStale ? "YES" : "NO")}";
            Raylib.DrawText(badges, x + 16, y + 156, 16, new Color(145, 170, 200, 255));
        }

        private static Color HeatColor(float v, int alpha)
        {
            v = Math.Clamp(v, 0.0f, 1.0f);
            int r = (int)(Math.Clamp(v * 2.2f - 0.5f, 0.0f, 1.0f) * 255);
            int g = (int)(MathF.Sin(v * MathF.PI) * 230);
            int b = (int)(Math.Clamp(1.1f - v * 1.6f, 0.1f, 1.0f) * 220);
            return new Color(r, g, b, alpha);
        }
    }

    public sealed class DualRFReceiver : IDisposable
    {
        public const int PacketSize = 608;
        public const uint Magic = 0x44524632u; // "DRF2"

        private readonly Socket _socket;
        private readonly byte[] _buf = new byte[PacketSize];

        public ushort Flags { get; private set; }
        public ulong TimestampNs { get; private set; }
        public uint Seq { get; private set; }
        public float LatencyMs { get; private set; }
        public readonly float[] Axes = new float[4];
        public readonly float[] GtAxes = new float[4];
        public Vector3 VirtualGyro { get; private set; }
        public Vector3 VirtualAccel { get; private set; }
        public float ActivityGateProb { get; private set; }
        public int GestureId { get; private set; }
        public float RssiVal { get; private set; }
        public sbyte TxPowerLevel { get; private set; }
        public byte LinkQuality { get; private set; }
        public ushort NumBins { get; private set; } = 64;
        public readonly float[] CsiMag = new float[64];
        public readonly float[] CsiPhase = new float[64];

        public DualRFReceiver(int port)
        {
            _socket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
            _socket.Bind(new IPEndPoint(IPAddress.Any, port));
            _socket.Blocking = false;
        }

        public bool PollLatest()
        {
            bool updated = false;
            while (_socket.Available > 0)
            {
                try
                {
                    int n = _socket.Receive(_buf);
                    if (n != PacketSize) continue;
                    if (BinaryPrimitives.ReadUInt32LittleEndian(_buf.AsSpan(0, 4)) != Magic) continue;
                    Parse(_buf);
                    updated = true;
                }
                catch (SocketException)
                {
                    break;
                }
            }
            return updated;
        }

        private void Parse(ReadOnlySpan<byte> s)
        {
            Flags = BinaryPrimitives.ReadUInt16LittleEndian(s.Slice(6, 2));
            TimestampNs = BinaryPrimitives.ReadUInt64LittleEndian(s.Slice(8, 8));
            Seq = BinaryPrimitives.ReadUInt32LittleEndian(s.Slice(16, 4));
            LatencyMs = BinaryPrimitives.ReadSingleLittleEndian(s.Slice(20, 4));
            MemoryMarshal.Cast<byte, float>(s.Slice(24, 16)).CopyTo(Axes);
            MemoryMarshal.Cast<byte, float>(s.Slice(40, 16)).CopyTo(GtAxes);
            VirtualGyro = new Vector3(
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(56, 4)),
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(60, 4)),
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(64, 4)));
            VirtualAccel = new Vector3(
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(68, 4)),
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(72, 4)),
                BinaryPrimitives.ReadSingleLittleEndian(s.Slice(76, 4)));
            ActivityGateProb = BinaryPrimitives.ReadSingleLittleEndian(s.Slice(80, 4));
            GestureId = BinaryPrimitives.ReadInt32LittleEndian(s.Slice(84, 4));
            RssiVal = BinaryPrimitives.ReadSingleLittleEndian(s.Slice(88, 4));
            TxPowerLevel = unchecked((sbyte)s[92]);
            LinkQuality = s[93];
            NumBins = Math.Min((ushort)64, BinaryPrimitives.ReadUInt16LittleEndian(s.Slice(94, 2)));
            MemoryMarshal.Cast<byte, float>(s.Slice(96, 256)).CopyTo(CsiMag);
            MemoryMarshal.Cast<byte, float>(s.Slice(352, 256)).CopyTo(CsiPhase);
        }

        public void Dispose() => _socket.Dispose();
    }
}
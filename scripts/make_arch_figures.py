"""Architecture figures for HiAV-FFIA, the cross-modal connector and AV-Lite (vector SVG).

Writes docs/pdf_src/hiav_figures.html (one <figure data-name=...> per figure, same palette as
docs/pdf_src/hyperavnet.html); export each SVG to paper/figures/<name>.pdf with
    python scripts/make_arch_figures.py
    NODE_PATH=$(npm root -g) node scripts/export_svg_figures.js docs/pdf_src/hiav_figures.html paper/figures
"""
import os
import random

AUD, AUD_BG = '#0f766e', '#e6f4f2'
VID, VID_BG = '#b45309', '#fdf1e3'
FUS, FUS_BG = '#4338ca', '#ecebfb'
HYP, HYP_BG = '#9d174d', '#fbe9f1'
HEAD, HEAD_BG = '#334155', '#eef1f5'
INK, MUTED, LINE = '#1b1f24', '#64748b', '#475569'


class SVG:
    def __init__(self, w, h, mid, oy=0):
        self.w, self.h, self.mid, self.el, self.oy = w, h, mid, [], oy

    def add(self, s):
        self.el.append(s)

    def box(self, x, y, w, h, title, sub=(), col=FUS, bg=FUS_BG, fs=11, sw=1.4, rx=7, dash=False, sub_fs=9.5):
        d = ' stroke-dasharray="5 3"' if dash else ''
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{bg}" stroke="{col}" stroke-width="{sw}"{d}/>')
        lines = [title] + list(sub)
        n = len(lines)
        lh = sub_fs + 4
        y0 = y + h / 2 - (n - 1) * lh / 2 + 4
        for i, t in enumerate(lines):
            if i == 0 and title:
                self.add(f'<text x="{x + w / 2}" y="{y0}" font-weight="700" fill="{col}" font-size="{fs}">{t}</text>')
            elif t:
                self.add(f'<text x="{x + w / 2}" y="{y0 + i * lh}" font-size="{sub_fs}" fill="#334155">{t}</text>')

    def text(self, x, y, t, fs=9.5, col=MUTED, anchor='middle', weight='400', italic=False):
        st = ' font-style="italic"' if italic else ''
        self.add(f'<text x="{x}" y="{y}" font-size="{fs}" fill="{col}" text-anchor="{anchor}" font-weight="{weight}"{st}>{t}</text>')

    def arrow(self, d, col=LINE, dash=False, w=1.4, both=False, end=True):
        da = ' stroke-dasharray="4 3"' if dash else ''
        me = f' marker-end="url(#{self.mid})"' if end else ''
        ms = f' marker-start="url(#{self.mid}s)"' if both else ''
        self.add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"{da}{me}{ms}/>')

    def step(self, x, y, k):
        self.add(f'<circle cx="{x}" cy="{y}" r="8.5" fill="{HEAD}"/>'
                 f'<text x="{x}" y="{y + 3.6}" font-size="10" font-weight="700" fill="#fff">{k}</text>')

    def plus(self, x, y, r=10):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff" stroke="{HEAD}" stroke-width="1.4"/>'
                 f'<text x="{x}" y="{y + 4.6}" font-size="14" fill="{HEAD}">+</text>')

    def svg(self):
        m = self.mid
        defs = (f'<defs><marker id="{m}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker>'
                f'<marker id="{m}s" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="6" markerHeight="6" '
                f'orient="auto"><path d="M10,0 L0,5 L10,10 z" fill="{LINE}"/></marker></defs>')
        return (f'<svg viewBox="0 {self.oy} {self.w} {self.h}" xmlns="http://www.w3.org/2000/svg">{defs}'
                f'<g font-size="11" text-anchor="middle" font-family="Inter, Liberation Sans, sans-serif">'
                + '\n'.join(self.el) + '</g></svg>')


# ----------------------------------------------------------------------------- 1. HiAV-FFIA overview
def hiav_overview():
    s = SVG(1000, 446, 'hv', oy=-16)
    s.box(10, 50, 96, 50, 'audio', ['2 s waveform'], AUD, AUD_BG)
    s.box(10, 250, 96, 50, 'video', ['16 frames'], VID, VID_BG)
    s.add(f'<rect x="118" y="22" width="372" height="306" rx="10" fill="none" stroke="{MUTED}" stroke-width="1" stroke-dasharray="5 4"/>')
    for i in range(4):
        x = 130 + i * 92
        s.box(x, 50, 72, 50, f'S{i}', [f'stage {i}'], AUD, AUD_BG)
        s.box(x, 250, 72, 50, f'S{i}', [f'stage {i}'], VID, VID_BG)
        if i == 0:
            s.arrow('M106,75 L128,75')
            s.arrow('M106,275 L128,275')
        else:
            s.arrow(f'M{x - 20},75 L{x - 2},75')
            s.arrow(f'M{x - 20},275 L{x - 2},275')
            cx = x + 36
            s.box(cx - 34, 148, 68, 54, f'C{i}', ['connector'], FUS, FUS_BG)
            s.arrow(f'M{cx - 12},100 L{cx - 12},146')
            s.arrow(f'M{cx + 12},148 L{cx + 12},102')
            s.arrow(f'M{cx - 12},250 L{cx - 12},204')
            s.arrow(f'M{cx + 12},202 L{cx + 12},248')
    s.text(478, 40, 'EfficientAT mn10 (AudioSet)', 10, AUD, 'end', '600')
    s.text(478, 318, 'X3D-M (Kinetics-400)', 10, VID, 'end', '600')
    s.text(304, 352, 'AV-MixNet encoder: read → mix → write connectors after stages 1–3', 9.5, MUTED)
    # step 1: events from stage-1 maps
    s.arrow('M248,50 L248,8 L622,8 L622,12')
    s.arrow('M248,300 L248,335 L558,335')
    s.box(560, 14, 124, 46, 'audio events', ['top-4 onset bins / step'], AUD, AUD_BG, fs=10.5)
    s.box(560, 312, 124, 46, 'video events', ['top-8 motion spots / frame'], VID, VID_BG, fs=10.5)
    s.step(560, 14, 1)
    s.step(560, 312, 1)
    s.text(410, 4, 'EEAF: CLS + hypercomplex transformer over the k events', 9, MUTED)
    # context + moments
    s.arrow('M478,75 L700,75')
    s.arrow('M478,275 L700,275')
    s.text(520, 90, 'last-stage', 9, MUTED, 'start')
    s.text(520, 101, 'tokens', 9, MUTED, 'start')
    s.text(520, 262, 'last-stage tokens', 9, MUTED, 'start')
    s.arrow('M684,37 L712,37 L712,63')
    s.arrow('M684,335 L712,335 L712,287')
    s.plus(712, 75)
    s.plus(712, 275)
    s.arrow('M722,75 L734,75')
    s.arrow('M722,275 L734,275')
    s.box(736, 52, 110, 46, 'audio moments', ['M = 8 × 0.25 s'], AUD, AUD_BG, fs=10.5)
    s.box(736, 252, 110, 46, 'video moments', ['M = 8 × 0.25 s'], VID, VID_BG, fs=10.5)
    s.box(736, 128, 110, 96, 'component fuse', ['[a, v, a⊙v, a−v]', 'one Hamilton', 'product', '→ fused moments'], HYP, HYP_BG, fs=10.5)
    s.arrow('M791,98 L791,126')
    s.arrow('M791,252 L791,226')
    # right column: relevance, segments, clip, head
    s.box(868, 70, 124, 46, 'relevance', ['r_t = σ(w·m_t)'], HYP, HYP_BG, fs=10.5)
    s.step(868, 70, 2)
    s.arrow('M846,150 L857,150 L857,93 L866,93')
    s.box(868, 138, 124, 50, 'segments', ['4 × 0.5 s, r-weighted'], FUS, FUS_BG, fs=10.5)
    s.arrow('M846,170 L866,170')
    s.arrow('M930,116 L930,136')
    s.box(868, 214, 124, 46, 'clip token', ['attention pooling'], FUS, FUS_BG, fs=10.5)
    s.arrow('M930,188 L930,212')
    s.box(868, 316, 124, 50, 'classifier → ŷ', ['[f_c ; z ; ā ; v̄]'], HEAD, HEAD_BG, fs=10.5)
    s.arrow('M930,260 L930,314')
    s.text(938, 284, 'f_c', 9.5, FUS, 'start', '600')
    s.arrow('M470,328 L470,398 L930,398 L930,368', dash=True)
    s.text(700, 414, 'z: aggregated connector summaries · ā, v̄: last-stage audio / video features (+ auxiliary heads)', 9, MUTED)
    s.text(922, 310, 'level heads ℓ_m, ℓ_s, ℓ_c', 8.5, MUTED, 'end')
    return s.svg()


# ----------------------------------------------------------------------------- 2. temporal hierarchy + losses + session
def hiav_hierarchy():
    rnd = random.Random(3)
    s = SVG(1000, 500, 'hh')
    X0, W = 130, 680            # 2 s -> 680 px; one moment = 85 px
    mw = W / 8
    for k in range(9):
        x = X0 + k * mw
        s.add(f'<line x1="{x}" y1="26" x2="{x}" y2="318" stroke="#d5d9df" stroke-dasharray="2 3"/>')
        s.text(x, 20, f'{0.25 * k:.2f} s', 8.5)
    rows = [(45, 'events', 'EEAF, one token', 'per time step'), (140, 'moments', 'fused, M = 8', 'relevance r_t'),
            (212, 'segments', 'G = 4, weights w', 'from r_t + query'), (282, 'clip', 'attention pooling', '')]
    for y, a, b, c in rows:
        s.text(12, y + 12, a, 11, INK, 'start', '700')
        s.text(12, y + 25, b, 9, MUTED, 'start')
        if c:
            s.text(12, y + 36, c, 9, MUTED, 'start')
    # events: audio steps with top-k onset bins, video frames with top-k hotspots
    s.add(f'<rect x="{X0}" y="40" width="{W}" height="26" fill="{AUD_BG}" stroke="{AUD}" stroke-width="0.8"/>')
    steps = 25
    for t in range(steps):
        x = X0 + (t + 0.5) * W / steps
        for _ in range(4):
            s.add(f'<circle cx="{x + rnd.uniform(-4, 4):.1f}" cy="{rnd.uniform(44, 62):.1f}" r="1.9" fill="{AUD}"/>')
    for t in range(16):
        x = X0 + t * W / 16 + 2
        w = W / 16 - 4
        s.add(f'<rect x="{x:.1f}" y="72" width="{w:.1f}" height="30" rx="2" fill="{VID_BG}" stroke="{VID}" stroke-width="0.8"/>')
        for _ in range(8):
            s.add(f'<circle cx="{x + rnd.uniform(4, w - 4):.1f}" cy="{rnd.uniform(76, 98):.1f}" r="1.7" fill="{VID}"/>')
    s.text(X0 + W + 8, 57, 'audio: top-4 onset bins', 8.5, AUD, 'start')
    s.text(X0 + W + 8, 90, 'video: top-8 motion spots', 8.5, VID, 'start')
    # moments with relevance bars
    rel = [0.30, 0.80, 0.92, 0.48, 0.22, 0.62, 0.96, 0.40]
    for k, r in enumerate(rel):
        x = X0 + k * mw + 4
        h = 22 * r
        s.add(f'<rect x="{x + mw / 2 - 12:.1f}" y="{136 - h:.1f}" width="16" height="{h:.1f}" fill="{HYP}" opacity="0.75"/>')
        s.add(f'<rect x="{x:.1f}" y="140" width="{mw - 8:.1f}" height="30" rx="4" fill="{FUS_BG}" stroke="{FUS}" stroke-width="1.1"/>')
        s.text(x + mw / 2 - 4, 159, f'm{k + 1}', 9.5, FUS, 'middle', '600')
    s.text(X0 + W + 8, 125, 'r_t (bars)', 8.5, HYP, 'start')
    # segments: weighted pooling of 2 moments each
    segw = []
    for g in range(4):
        a, b = rel[2 * g], rel[2 * g + 1]
        wa = a / (a + b)
        segw.append((wa, 1 - wa))
        sx = X0 + g * 2 * mw + 4
        for j, wj in enumerate((wa, 1 - wa)):
            mx = X0 + (2 * g + j) * mw + mw / 2
            s.add(f'<line x1="{mx:.1f}" y1="170" x2="{sx + mw - 4:.1f}" y2="210" stroke="{FUS}" stroke-width="{0.6 + 4 * wj:.1f}" opacity="0.7"/>')
        s.add(f'<rect x="{sx:.1f}" y="210" width="{2 * mw - 8:.1f}" height="30" rx="4" fill="{FUS_BG}" stroke="{FUS}" stroke-width="1.1"/>')
        s.text(sx + mw - 4, 229, f's{g + 1}', 9.5, FUS, 'middle', '600')
    # clip
    cw = [0.18, 0.31, 0.17, 0.34]
    for g, c in enumerate(cw):
        mx = X0 + (2 * g + 1) * mw
        s.add(f'<line x1="{mx:.1f}" y1="240" x2="{X0 + W / 2:.1f}" y2="280" stroke="{FUS}" stroke-width="{0.6 + 6 * c:.1f}" opacity="0.7"/>')
    s.add(f'<rect x="{X0 + 4}" y="280" width="{W - 8}" height="30" rx="4" fill="{FUS_BG}" stroke="{FUS}" stroke-width="1.1"/>')
    s.text(X0 + W / 2, 299, 'clip token f_c  →  classifier (with AV-MixNet features)', 9.5, FUS, 'middle', '600')
    # right: heads and losses
    R = X0 + W + 8
    s.text(R, 160, 'head ℓ_m', 9, HEAD, 'start', '600')
    s.text(R, 230, 'head ℓ_s', 9, HEAD, 'start', '600')
    s.text(R, 300, 'head ℓ_c', 9, HEAD, 'start', '600')
    s.arrow(f'M{R + 92},292 C{R + 112},270 {R + 112},252 {R + 92},234', col=HYP)
    s.arrow(f'M{R + 92},222 C{R + 112},200 {R + 112},182 {R + 92},164', col=HYP)
    s.step(R + 128, 230, 4)
    s.text(R + 112, 330, 'consistency: KL from', 8.5, HYP, 'middle')
    s.text(R + 112, 341, 'clip → segment → moment', 8.5, HYP, 'middle')
    # legend line for alignment / weak supervision
    s.step(140, 336, 3)
    s.text(152, 340, 'audio–video alignment: InfoNCE between a_t and v_t at the moment, segment and clip levels (other times and clips are negatives)', 9, INK, 'start')
    s.text(152, 354, 'weak supervision: the clip label trains ℓ_c and the mean of ℓ_s and of ℓ_m (multiple-instance style); no frame-level labels are needed', 9, MUTED, 'start')
    # step 5: session context
    s.add(f'<rect x="10" y="372" width="980" height="120" rx="10" fill="none" stroke="{MUTED}" stroke-dasharray="5 4"/>')
    s.step(28, 390, 5)
    s.text(42, 394, 'session context (second stage, on cached clip embeddings)', 10.5, INK, 'start', '700')
    ctx = {2, 5, 8, 11}
    for k in range(13):
        x = 30 + k * 40
        if k == 6:
            col, bg, lab = FUS, FUS, 'i'
        elif k in ctx:
            col, bg, lab = FUS, FUS_BG, ''
        else:
            col, bg, lab = MUTED, '#fff', ''
        s.add(f'<rect x="{x}" y="420" width="32" height="26" rx="4" fill="{bg}" stroke="{col}" stroke-width="1.1"/>')
        if lab:
            s.text(x + 16, 437, 'clip i', 8.5, '#fff', 'middle', '700')
    s.text(282, 476, 'clips of one recording session (same split); K = 4 others sampled as an unordered set — never labels, never clip i itself', 9, MUTED)
    for k in sorted(ctx):
        s.arrow(f'M{30 + k * 40 + 16},420 L{30 + k * 40 + 16},410', col=FUS, w=1, end=False)
    s.arrow(f'M{30 + 2 * 40 + 16},410 L610,410 L610,418', col=FUS, w=1)
    s.text(470, 405, 'context (keys / values)', 8.5, FUS)
    s.arrow('M286,446 L286,452 L600,452 L600,446 L610,446', col=FUS, w=1.4)
    s.text(470, 464, 'query', 8.5, FUS)
    s.box(612, 410, 170, 50, 'gated hyper cross-attn', ['query: clip i · keys/values: context', 'gate tanh(g), g = 0 at init'], FUS, FUS_BG, fs=10, sub_fs=8.5)
    s.arrow('M782,435 L812,435')
    s.box(814, 410, 160, 50, 'classifier → ŷ_i', ['K = 0: same head,', 'no context (baseline)'], HEAD, HEAD_BG, fs=10, sub_fs=8.5)
    return s.svg()


# ----------------------------------------------------------------------------- 3. connector (read -> mix -> write)
def connector():
    s = SVG(1000, 370, 'cn', oy=-12)
    for lane, (y, col, bg, lab, shape, toks) in enumerate([
            (24, AUD, AUD_BG, 'audio map', 'C × T × F', 'T × P_a'), (226, VID, VID_BG, 'video map', 'C × T × H × W', 'T × g²')]):
        # feature map
        if lane == 0:
            s.add(f'<rect x="14" y="{y + 10}" width="110" height="60" fill="{bg}" stroke="{col}" stroke-width="1.3"/>')
            for k in range(1, 8):
                s.add(f'<line x1="{14 + k * 13.75}" y1="{y + 10}" x2="{14 + k * 13.75}" y2="{y + 70}" stroke="{col}" stroke-width="0.4"/>')
        else:
            for k in range(3, -1, -1):
                s.add(f'<rect x="{14 + k * 8}" y="{y + 10 - k * 6}" width="84" height="60" fill="{bg}" stroke="{col}" stroke-width="1.1"/>')
        s.text(69, y + 88 if lane == 0 else y - 16, f'{lab}  ({shape})', 9, col, 'middle', '600')
        # read
        s.box(160, y, 170, 82, 'read', ['avg+max pool → ' + toks + ' tokens', 'H / PHM projection → D', '+ shared time embedding', '+ modality, slot embedding'],
              col, bg, fs=11, sub_fs=8.8)
        s.arrow(f'M126,{y + 40} L158,{y + 40}')
        # token grid
        P = 2 if lane == 0 else 4
        for t in range(8):
            for p in range(P):
                s.add(f'<rect x="{340 + t * 6.5}" y="{y + 26 + p * 7 - (P - 2) * 7}" width="5.5" height="5.5" fill="{col}" opacity="0.75"/>')
        # write
        wy = y
        s.add(f'<rect x="602" y="{wy - 4}" width="230" height="90" rx="8" fill="#fff" stroke="{col}" stroke-width="1.3"/>')
        s.text(717, wy + 9, 'write (sum of)', 10, col, 'middle', '700')
        items = [('x-attn → proj C → upsample', HEAD, HEAD_BG), ('FiLM: γ_t ⊙ x + β_t', HEAD, HEAD_BG),
                 ('hcFiLM: PHM([o, t, o⊙t, o−t]) → γ, β', HYP, HYP_BG), ('guide: cross-modal attention map', HEAD, HEAD_BG)]
        for k, (t, c2, b2) in enumerate(items):
            s.add(f'<rect x="610" y="{wy + 15 + k * 17}" width="214" height="14" rx="3" fill="{b2}" stroke="{c2}" stroke-width="0.8"/>')
            s.text(717, wy + 25.5 + k * 17, t, 8.5, c2, 'middle', '600' if c2 == HYP else '400')
        # residual + layer scale
        s.plus(872, y + 41)
        s.arrow(f'M832,{y + 41} L860,{y + 41}')
        ly = y + 66 if lane == 0 else y + 12
        s.text(872, ly, '× λ_s', 9.5, INK, 'middle', '600')
        s.text(872, ly + 12, '(depth-scheduled)', 8, MUTED)
        s.arrow(f'M882,{y + 41} L918,{y + 41}')
        s.text(958, y + 38, lab.split()[0] + ' map′', 10, col, 'middle', '700')
        s.text(958, y + 51, '(next stage)', 8.5, MUTED)
        top = y - 10 if lane == 0 else y + 104
        x0 = 69 if lane == 0 else 112
        s.arrow(f'M{x0},{y + 10 if lane == 0 else y + 56} L{x0},{top} L872,{top} L872,{y + 30 if lane == 0 else y + 52}', dash=True)
    s.text(470, 9, 'residual: x', 8.5, MUTED)
    s.text(470, 326, 'residual: x', 8.5, MUTED)
    # mix
    s.box(420, 112, 160, 110, 'mix', ['SRA transformer', 'Q: all A + V tokens', 'K, V: 1 per (modality, t)', '+ Mix-FFN', '(DW conv over time)'],
          FUS, FUS_BG, fs=12, sub_fs=8.8)
    s.arrow('M392,66 C410,66 405,112 440,112')
    s.arrow('M392,268 C410,268 405,222 440,222')
    s.arrow('M580,140 C600,140 590,70 600,70')
    s.arrow('M580,194 C600,194 590,270 600,270')
    s.text(612, 166, 'mixed tokens,', 8.5, FUS, 'start')
    s.text(612, 177, 'per-modality summaries', 8.5, FUS, 'start')
    s.text(500, 352, 'layer kind of every projection: hyper (fixed quaternion) · PHM (learned algebra) · real (dense ablation)', 9, MUTED)
    return s.svg()


# ----------------------------------------------------------------------------- 4. AV-Lite
def avlite():
    s = SVG(1000, 370, 'al')
    s.box(10, 30, 92, 64, 'frames', ['3 × 16 × 224²'], VID, VID_BG)
    s.box(122, 30, 116, 64, 'Conv3d stem', ['3×1×1, time stride 2', 'init: temporal average'], VID, VID_BG, fs=10.5, sub_fs=8.8)
    s.arrow('M102,62 L120,62')
    for k in range(4, -1, -1):
        s.add(f'<rect x="{256 + k * 5}" y="{36 - k * 3}" width="38" height="54" fill="#fff" stroke="{VID}" stroke-width="1"/>')
    s.text(281, 108, '8 slices', 9, VID, 'middle', '600')
    s.arrow('M238,62 L254,62')
    xs = [330 + i * 118 for i in range(4)]
    for i, x in enumerate(xs):
        s.box(x, 26, 98, 44, f'2-D stage {i}', ['per slice, shared'], VID, VID_BG, fs=10.5, sub_fs=8.5)
        s.box(x, 80, 98, 44, 'slice join', ['DW 3×1×1 · GELU · H₁ₓ₁ₓ₁'], HYP, HYP_BG, fs=10, sub_fs=8)
        s.arrow(f'M{x + 49},70 L{x + 49},78')
        if i == 0:
            s.arrow(f'M{306},62 L{x - 2},48')
        else:
            s.arrow(f'M{x - 20},102 L{x - 8},102 L{x - 8},48 L{x - 2},48')
        s.box(x, 266, 98, 44, f'stage {i}', ['EfficientAT'], AUD, AUD_BG, fs=10.5, sub_fs=8.5)
        if i:
            s.arrow(f'M{x - 20},288 L{x - 2},288')
    s.text(xs[0] + 49, 140, 'zero-init residual: starts as the image encoder', 8.5, HYP, 'middle')
    s.box(10, 266, 92, 44, 'audio', ['2 s waveform'], AUD, AUD_BG)
    s.arrow(f'M102,288 L{xs[0] - 2},288')
    for i in (2, 3):
        cx = xs[i] + 49
        s.box(cx - 46, 168, 92, 60, f'connector C{i}', ['SRA + PHM', 'x-attn + hcFiLM'], FUS, FUS_BG, fs=10, sub_fs=8.5)
        s.arrow(f'M{cx - 14},124 L{cx - 14},166')
        s.arrow(f'M{cx + 14},168 L{cx + 14},126')
        s.arrow(f'M{cx - 14},266 L{cx - 14},230')
        s.arrow(f'M{cx + 14},228 L{cx + 14},264')
    s.box(840, 168, 150, 60, 'head → ŷ', ['[z ; ā ; v̄]', '+ auxiliary A / V heads'], HEAD, HEAD_BG, fs=10.5, sub_fs=8.5)
    s.arrow(f'M{xs[3] + 95},198 L838,198')
    s.arrow(f'M{xs[3] + 98},102 L915,102 L915,166')
    s.arrow(f'M{xs[3] + 98},288 L915,288 L915,230')
    # PHM inset
    s.add(f'<rect x="10" y="322" width="980" height="42" rx="8" fill="{HYP_BG}" stroke="{HYP}" stroke-width="1"/>')
    s.text(24, 340, 'PHM layer:', 10, HYP, 'start', '700')
    s.text(96, 340, 'W = Σᵢ Aᵢ ⊗ Sᵢ,   Aᵢ ∈ ℝⁿˣⁿ learned (initialised at the quaternion rule, n = 4),   Sᵢ ∈ ℝ^(d_out/n × d_in/n)', 9.5, INK, 'start')
    s.text(96, 355, '≈ 1/n of the parameters of a dense layer; folded into one dense matrix for deployment (no run-time overhead)', 9, MUTED, 'start')
    return s.svg()


FIGS = [('hiav_overview', hiav_overview, 'HiAV-FFIA overview'), ('hiav_hierarchy', hiav_hierarchy, 'HiAV-FFIA hierarchy, losses and session context'),
        ('connector', connector, 'Cross-modal connector'), ('avlite', avlite, 'AV-Lite')]

if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, 'docs', 'pdf_src', 'hiav_figures.html')
    body = '\n'.join(f'<h3>{t}</h3>\n<figure data-name="{n}">{f()}</figure>' for n, f, t in FIGS)
    html = ('<!doctype html><html><head><meta charset="utf-8"><title>HiAV-FFIA figures</title>'
            '<style>body{font-family:Inter,sans-serif;max-width:1040px;margin:20px auto;background:#fff}'
            'figure{margin:0 0 30px}figure svg{width:100%;height:auto}</style></head><body>' + body + '</body></html>')
    with open(out, 'w') as f:
        f.write(html)
    print('wrote', out)

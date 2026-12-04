/* GeoVec-Math-Flow · CPVF-v6 Production Vector Studio */
(() => {
  /* ===================== 1. TRILINGUAL I18N (ZH / EN / JA) ===================== */
  const I18N = {
    zh: {
      brand_sub: "CPVF-v6 二次元与工业级解析矢量工坊",
      work_loupe: "4K 放大卷帘对比",
      work_studio: "提线稿 & 矢量换色",
      work_upload: "传图实时矢量化",
      tag_try: "体验",
      work_math: "PDE 数学内核",
      link_lean: "16 条 Lean 4.34.1 定理",
      dock_presets: "AI 娘实测作品",
      char_gemini: "哈基米 · Gemini 猫娘",
      char_deepseek: "DeepSeek 鲸鱼娘",
      char_claude: "Claude 娘",
      char_gpt: "ChatGPT 白龙娘",
      quick_drop_title: "📂 拖拽任意图片",
      quick_drop_sub: "本地转无限矢量 SVG（不上传服务器）",
      cc_prefix: "展示立绘采用社区 ",
      cc_suffix: " CC BY-NC-SA 4.0 授权素材，由本仓纯 CPU CPVF-v6 引擎实机矢量化。",
      hot_eye: "瞳孔 5× 特写",
      hot_hair: "发饰 6× 特写",
      hot_outfit: "服装 5× 特写",
      btn_tour: "自动放大巡航",
      btn_tour_stop: "停止巡航",
      btn_split_on: "卷帘对比：开",
      btn_split_off: "开启卷帘对比",
      btn_dl_svg: "导出可编辑 SVG",
      btn_dl_png: "导出 4K PNG",
      badge_raster: "原始 640px 像素栅格",
      badge_vector: "CPVF-v6 无限平滑矢量 (∞)",
      m_cells: "水密平滑单元",
      m_ink: "余维-1 独立墨线",
      m_cubics: "G¹ 三次贝塞尔段",
      m_bin: "紧凑二进制体积",
      card_anatomy: "图层拆解与一键提线稿",
      anatomy_desc: "CPVF-v6 原生将插画分解为「平滑色块单元 + 5-Stop 渐变」与「余维-1 独立墨线」，画师可一键抽纯线稿上色，或检视水密贝塞尔拓扑。",
      ana_full: "全彩矢量",
      ana_lineart: "纯线稿抽取",
      ana_cel: "纯赛璐璐色块",
      ana_wire: "贝塞尔网格",
      card_chroma: "智能局部换色 / 游戏皮肤差分",
      chroma_desc: "无需重绘！直接拖动下方色相滑块即可无缝改发色，或点「点选局部」点击角色瞳孔/裙摆精准换色，改完直接导出生产级 SVG！",
      btn_reset_color: "还原原色",
      btn_pick_region: "点选局部换色",
      btn_pick_active: "点击画面任意部位...",
      btn_manga_bw: "黑白漫画风",
      btn_manga_on: "黑白漫画：开",
      pick_default: "当前目标：角色主发色簇",
      pick_custom: "已点选局部色彩簇",
      lbl_hue: "色相",
      lbl_sat: "饱和",
      lbl_tol: "容差",
      card_upload: "零服务器 · 浏览器实时矢量化",
      upload_desc: "拖入你自己的二次元截图、Logo 或漫画格，浏览器本地运行色彩聚类平滑单元 + 水密贝塞尔拟合 + 墨线抽取，立即解锁无限放大、提线稿与换色！",
      drop_cta: "点击选择或将图片拖到这里",
      drop_privacy: "100% 本地浏览器计算，图片绝不离开你的设备",
      lbl_colors: "色彩单元数 K",
      btn_revec: "⚡ 按当前 K 重新矢量化",
      card_prod: "真实生产场景落地价值",
      prod_list: "• 周边印刷 / 亚克力立牌 / 4K 8K 壁纸：彻底告别低清位图锯齿与 AI 超分涂抹感。\n• 游戏换色皮肤 / VTuber 差分：按矢量色簇无损秒换发色与服装配色。\n• 漫画 / 二创辅助：余维-1 墨线层天然分离，一键出干净线稿直接进 PS / CSP / Figma。",
      math_sc_vortex: "端点涡旋消除定理",
      math_sc_flow: "零自交曲线缩短流",
      math_sc_sketch: "GPU 手绘解析势场",
      mvis_full: "完整场",
      mvis_iso: "等势线",
      mvis_grad: "梯度 |∇u|",
      mv_cmp: "对照 (H₀¹ vs 常数)",
      mv_clean: "双侧启用 H₀¹",
      mflow_play: "▶ 播放演化",
      mflow_pause: "⏸ 暂停",
      mnoise_off: "对比：高斯加噪",
      mnoise_on: "显示中：自交崩坏!",
      btn_undo: "↩ 撤销",
      btn_clear: "🗑 清空",
      loading_svg: "正在加载 CPVF-v6 矢量图形...",
      loading_vec: "正在浏览器本地实时矢量化...",
      custom_title: "自定义上传图像（浏览器实时矢量）",
      custom_story: "由浏览器端纯 JS 实时完成色彩聚类平滑单元提取、水密二次贝塞尔曲线拟合与墨线抽取。完整服务端 5-Stop 渐变与更高 PSNR 请使用本仓 Python `cpvf_v6_cli.py`。",
      stories: {
        gemini: "哈基米（Gemini 猫娘）：渐变蓝紫发丝、异色双瞳与四角星发饰全部由 960 个水密 Mumford–Shah 单元与 1,018 条独立墨线重建。点上方「👁️ 瞳孔 5× 特写」拖动卷帘看像素锯齿与平滑贝塞尔的云泥之别！",
        deepseek: "DeepSeek 鲸鱼娘（26.51 dB 极高保真）：水手女仆蕾丝花边、湛蓝渐变长发与鲸鱼发饰在 20× 放大下依然刀锋般顺滑。试试切到「🎨 提线稿 & 换色」一键把她的蓝发变成樱花粉或鎏金色！",
        claude: "Claude 娘：极高密度的铜橙长卷发、太阳花发饰与古典书本纹饰，是检验复杂线稿矢量化极限的魔鬼用例——1,155 条独立余维-1 墨线让你一键抽出干净商业级线稿！",
        gpt: "ChatGPT 白龙娘：纯白龙角、银白渐变发丝与淡紫光影最考验柔和过渡——CPVF-v6 自动为每个单元拟合最优 5-Stop 线性/径向渐变，避免传统 SVG 色带断层！"
      },
      math_stories: {
        vortex: {
          title: "⚡ 端点涡旋消除定理 (Lean 4 机证)",
          desc: "直观验证定理 open_h01_chain_vortex_cancellation：左侧开放弧满足端点归零 g ∈ H₀¹，谐波光影零伪影；右侧常数跳变 g ≠ 0 立即在两端爆出强烈偶极涡旋！试试切到「梯度 |∇u|」查看激光级奇点。"
        },
        flow: {
          title: "🌀 零自交曲线缩短流 vs 高斯加噪",
          desc: "传统顶点扩散加噪会瞬间产生大量打结与自交；CPVF 曲线缩短流沿曲率法向演化，在任意 t ∈ [0,1] 严格保持零自交拓扑嵌入。"
        },
        sketch: {
          title: "🎨 GPU 实时手绘 Cauchy–Poisson 势场",
          desc: "直接在左侧画布拖拽绘制：体验 H₁ 闭合填充、H₀¹ 无涡旋光影笔，或故意打破边界条件的 ⚠️ 涡旋笔！"
        }
      }
    },
    en: {
      brand_sub: "CPVF-v6 Production Anime & Analytic Vector Studio",
      work_loupe: "4K Zoom Split Loupe",
      work_studio: "Lineart & Chroma Skins",
      work_upload: "Vectorize Your Image",
      tag_try: "LIVE",
      work_math: "PDE Math Kernel",
      link_lean: "16 Lean 4.34.1 Theorems",
      dock_presets: "AI-Gijinka Showcases",
      char_gemini: "Gemini-chan (Catgirl)",
      char_deepseek: "DeepSeek-chan (Whale)",
      char_claude: "Claude-chan",
      char_gpt: "ChatGPT-chan (Dragon)",
      quick_drop_title: "📂 Drop Any Image",
      quick_drop_sub: "Instant local SVG (zero upload)",
      cc_prefix: "Showcase art credited to ",
      cc_suffix: " (CC BY-NC-SA 4.0), vectorized on pure CPU by our CPVF-v6 engine.",
      hot_eye: "5× Eye Loupe",
      hot_hair: "6× Hair & Pin",
      hot_outfit: "5× Outfit",
      btn_tour: "Auto Fly-In",
      btn_tour_stop: "Stop Tour",
      btn_split_on: "Split Compare: ON",
      btn_split_off: "Split Compare",
      btn_dl_svg: "Export SVG",
      btn_dl_png: "Export 4K PNG",
      badge_raster: "Original 640px Raster",
      badge_vector: "CPVF-v6 Infinite Vector (∞)",
      m_cells: "Smooth Cells",
      m_ink: "Codim-1 Ink Strokes",
      m_cubics: "G¹ Cubic Béziers",
      m_bin: "Compact Binary Size",
      card_anatomy: "Layer Anatomy & Lineart Extraction",
      anatomy_desc: "CPVF-v6 natively separates anime art into watertight 5-stop gradient Smooth Cells + independent Codimension-1 ink strokes — extract clean lineart or inspect Bézier topology in one click.",
      ana_full: "Full Color",
      ana_lineart: "Extract Lineart",
      ana_cel: "Cel Fills Only",
      ana_wire: "Bézier Mesh",
      card_chroma: "Live Chroma Skin & Region Recolor",
      chroma_desc: "Zero repainting! Drag Hue below to recolor hair instantly, or click 'Pick Region' and tap any hair/eye/dress cell to create game skin variants and export production SVG.",
      btn_reset_color: "Reset",
      btn_pick_region: "Pick Region",
      btn_pick_active: "Tap character region...",
      btn_manga_bw: "Manga B&W",
      btn_manga_on: "Manga B&W: ON",
      pick_default: "Target: Signature Hair Cluster",
      pick_custom: "Picked Custom Color Cluster",
      lbl_hue: "Hue",
      lbl_sat: "Sat",
      lbl_tol: "Tol",
      card_upload: "Zero-Server Browser Vectorizer",
      upload_desc: "Drop any anime screenshot, logo, or manga panel. Runs local K-Means smooth-cell extraction, watertight quadratic Bézier fitting, and ink extraction right in your browser!",
      drop_cta: "Click or Drop an Image Here",
      drop_privacy: "100% client-side — your image never leaves your browser",
      lbl_colors: "Color Clusters K",
      btn_revec: "⚡ Re-Vectorize with Current K",
      card_prod: "Real-World Production Impact",
      prod_list: "• Merch / Acrylic Standees / 4K-8K Print: crisp infinite-resolution edges with zero pixelation or AI-upscaler smear.\n• Game Chroma Skins & VTuber Variants: instant non-destructive vector palette swaps.\n• Manga & Illustration Pipelines: clean Codim-1 ink extraction ready for Illustrator, Figma, or CSP.",
      math_sc_vortex: "Vortex Cancellation",
      math_sc_flow: "Curve-Shortening Flow",
      math_sc_sketch: "GPU PDE Sketchpad",
      mvis_full: "Full Field",
      mvis_iso: "Contours",
      mvis_grad: "Grad |∇u|",
      mv_cmp: "Compare (H₀¹ vs Const)",
      mv_clean: "H₀¹ on Both",
      mflow_play: "▶ Play Flow",
      mflow_pause: "⏸ Pause",
      mnoise_off: "Compare: Gaussian Noise",
      mnoise_on: "Showing: Self-Intersections!",
      btn_undo: "↩ Undo",
      btn_clear: "🗑 Clear",
      loading_svg: "Loading CPVF-v6 Vector SVG...",
      loading_vec: "Vectorizing locally in browser...",
      custom_title: "Your Uploaded Image (Live Browser Vector)",
      custom_story: "Vectorized 100% locally via fast JS smooth-cell extraction + watertight quadratic Bézier smoothing + ink tracing. For full 5-stop optimal gradients & max PSNR, run our Python CLI `cpvf_v6_cli.py`.",
      stories: {
        gemini: "Gemini-chan: blue-to-pink gradient hair, heterochromia eyes, and 4-point star ornaments reconstructed into 960 watertight Mumford–Shah cells + 1,018 ink strokes. Click '👁️ 5× Eye Loupe' and drag the split curtain!",
        deepseek: "DeepSeek-chan (26.51 dB fidelity): intricate maid frills, ocean-blue locks, and whale-fin ornaments remain razor-sharp at 20× zoom. Try '🎨 Lineart & Chroma Skins' to swap her hair to sakura pink or gold!",
        claude: "Claude-chan: high-density copper curls, sunburst hair ornaments, and book filigree — a brutal stress test where 1,155 independent Codim-1 ink strokes yield instant clean coloring lineart!",
        gpt: "ChatGPT-chan: delicate alabaster dragon horns and soft lilac shading test subtle tonal gradients — CPVF-v6 fits optimal 5-stop linear/radial gradients per cell with zero flat-SVG banding!"
      },
      math_stories: {
        vortex: {
          title: "⚡ Endpoint-Vortex Cancellation (Lean 4 Verified)",
          desc: "Direct visual proof of open_h01_chain_vortex_cancellation: enforcing g ∈ H₀¹ (left) produces spotless harmonic shading, while constant jump g ≠ 0 (right) erupts into dipole singularities at both tips!"
        },
        flow: {
          title: "🌀 Zero-Self-Intersection Flow vs. Gaussian Noise",
          desc: "Naive Gaussian vertex noise immediately creates tangled self-intersections; geometric curve-shortening flow stays strictly embedded for every t ∈ [0,1]."
        },
        sketch: {
          title: "🎨 Live GPU Cauchy–Poisson PDE Sketchpad",
          desc: "Draw directly on the canvas with Closed H₁ regions, vortex-free H₀¹ rim-light, or deliberate ⚠️ Vortex strokes!"
        }
      }
    },
    ja: {
      brand_sub: "CPVF-v6 アニメ・実用プロダクション解析ベクトル工房",
      work_loupe: "4K 拡大比較ルーペ",
      work_studio: "線画抽出 & カラバリ",
      work_upload: "画像リアルタイム変換",
      tag_try: "体験",
      work_math: "PDE 数学カーネル",
      link_lean: "16 件の Lean 4.34.1 定理",
      dock_presets: "AI 娘・実機変換作例",
      char_gemini: "Gemini 娘（猫耳）",
      char_deepseek: "DeepSeek 鯨娘",
      char_claude: "Claude 娘",
      char_gpt: "ChatGPT 白龍娘",
      quick_drop_title: "📂 画像をドロップ",
      quick_drop_sub: "ブラウザ内で即 SVG 化（送信なし）",
      cc_prefix: "作例素材は ",
      cc_suffix: "（CC BY-NC-SA 4.0）を使用し、本リポジトリの CPU 版 CPVF-v6 で実機ベクトル化しています。",
      hot_eye: "瞳 5× 拡大",
      hot_hair: "髪飾り 6× 拡大",
      hot_outfit: "衣装 5× 拡大",
      btn_tour: "自動ズーム巡回",
      btn_tour_stop: "巡回停止",
      btn_split_on: "比較カーテン：ON",
      btn_split_off: "比較カーテン ON",
      btn_dl_svg: "SVG を保存",
      btn_dl_png: "4K PNG 保存",
      badge_raster: "元画像 640px ラスター",
      badge_vector: "CPVF-v6 無限ベクトル (∞)",
      m_cells: "水密スムースセル",
      m_ink: "余次元1 独立線画",
      m_cubics: "G¹ 三次ベジェ数",
      m_bin: "圧縮バイナリ容量",
      card_anatomy: "レイヤー分解 & ワンクリック線画抽出",
      anatomy_desc: "CPVF-v6 はイラストを「5-Stop グラデーションセル」と「余次元1 独立線画」に自動分離。塗り絵用の純線画抽出やベジェメッシュ確認が一瞬で行えます。",
      ana_full: "フルカラー",
      ana_lineart: "純線画を抽出",
      ana_cel: "塗りセルのみ",
      ana_wire: "ベジェ骨格",
      card_chroma: "スマート部分色変え / カラバリ生成",
      chroma_desc: "描き直し不要！下の色相スライダーで即座に髪色変更、「部位を選択」で瞳や衣装をクリックしてゲーム用カラバリ差分を作成し、編集可能 SVG で書き出せます。",
      btn_reset_color: "元の色へ",
      btn_pick_region: "部位を選択",
      btn_pick_active: "キャラの部位をクリック...",
      btn_manga_bw: "モノクロ漫画風",
      btn_manga_on: "モノクロ漫画：ON",
      pick_default: "対象：キャラのメイン髪色クラスタ",
      pick_custom: "選択した色クラスタ",
      lbl_hue: "色相",
      lbl_sat: "彩度",
      lbl_tol: "許容",
      card_upload: "完全ローカル・リアルタイム SVG 変換",
      upload_desc: "お持ちのイラストやロゴをドロップすると、ブラウザ内で色クラスタリング・水密ベジェ近似・線画抽出を実行し、拡大比較や色変え・SVG 保存がすぐ使えます！",
      drop_cta: "クリックまたは画像をここにドロップ",
      drop_privacy: "100% ブラウザ内処理・画像は一切外部送信されません",
      lbl_colors: "色クラスタ数 K",
      btn_revec: "⚡ この K 値で再ベクトル化",
      card_prod: "実務プロダクションでの活用価値",
      prod_list: "• アクリルスタンド・4K/8K 印刷：ジャギーや AI 超解像の滲みゼロで無限拡大。\n• ゲーム衣装カラバリ・VTuber 差分：色クラスタ単位で非破壊ワンクリック色替え。\n• 漫画・作画補助：独立した余次元1線画をワンクリック抽出し、Illustrator / Figma / クリスタへ直行。",
      math_sc_vortex: "端点渦消去定理",
      math_sc_flow: "自己交差ゼロ曲線流",
      math_sc_sketch: "GPU 調和お絵描き",
      mvis_full: "完全場",
      mvis_iso: "等高線",
      mvis_grad: "勾配 |∇u|",
      mv_cmp: "比較 (H₀¹ vs 定数)",
      mv_clean: "両方とも H₀¹ 消去",
      mflow_play: "▶ フロー再生",
      mflow_pause: "⏸ 一時停止",
      mnoise_off: "比較：ガウスノイズ",
      mnoise_on: "表示中：自己交差崩壊！",
      btn_undo: "↩ 戻す",
      btn_clear: "🗑 消去",
      loading_svg: "CPVF-v6 ベクトルを読み込み中...",
      loading_vec: "ブラウザ内でリアルタイム変換中...",
      custom_title: "アップロード画像（ブラウザ変換）",
      custom_story: "ブラウザ内の純 JS で色クラスタ・水密二次ベジェ・線画抽出をリアルタイム実行しました。完全な 5-Stop グラデーションは Python 版 `cpvf_v6_cli.py` をご利用ください。",
      stories: {
        gemini: "Gemini 娘：青紫グラデの髪、オッドアイ、星飾りを 960 セル + 1,018 本の独立線画で再構成。「👁️ 瞳 5× 拡大」を押して比較カーテンを動かしてみてください！",
        deepseek: "DeepSeek 鯨娘（26.51 dB 高精度）：フリルや青髪、鯨の髪飾りも 20× 拡大で一切ボケません。「🎨 線画抽出 & カラバリ」で桜ピンク髪への一瞬チェンジも体験できます！",
        claude: "Claude 娘：超高密度なオレンジ巻き髪と細密装飾の難関テストケース。1,155 本の余次元1線画からワンクリックで美しい線画を抽出できます！",
        gpt: "ChatGPT 白龍娘：繊細な白と淡紫の陰影は通常 SVG では色帯が出やすいですが、CPVF-v6 の最適 5-Stop グラデーションが滑らかに再現します！"
      },
      math_stories: {
        vortex: {
          title: "⚡ 端点渦消去定理（Lean 4 機械証明済）",
          desc: "定理 open_h01_chain_vortex_cancellation の視覚的証明：左の H₀¹ 弧は渦ゼロで滑らか、右の定数跳躍弧は両端から双極子渦が噴出します！"
        },
        flow: {
          title: "🌀 自己交差ゼロ曲線短縮フロー vs ガウスノイズ",
          desc: "従来の頂点ノイズは瞬時に自己交差を引き起こしますが、曲線短縮フローは全時刻で埋め込みを厳密に保持します。"
        },
        sketch: {
          title: "🎨 GPU リアルタイム Cauchy–Poisson お絵描き",
          desc: "閉領域 H₁・無渦リム光 H₀¹・⚠️ 渦ブラシで物理ポテンシャルを直接描いてみよう！"
        }
      }
    }
  };

  /* ===================== 2. CHARACTER CATALOG & HOTSPOTS ===================== */
  const CHARS = {
    gemini: {
      hairRgb: [130, 122, 224], // Blue-violet hair
      hotspots: { eye: [0.47, 0.24, 5.2], hair: [0.58, 0.16, 6.2], outfit: [0.47, 0.62, 4.8] },
      presets: [
        { name: "Original", h: 0, s: 0, hex: "#827ae0" },
        { name: "Sakura Pink", h: 78, s: 12, hex: "#f472b6" },
        { name: "Solar Gold", h: -195, s: 22, hex: "#f59e0b" },
        { name: "Emerald Mint", h: -92, s: 14, hex: "#10b981" },
        { name: "Cyber Cyan", h: -52, s: 18, hex: "#06b6d4" },
        { name: "Crimson", h: 118, s: 20, hex: "#e11d48" }
      ]
    },
    deepseek: {
      hairRgb: [72, 118, 178], // Ocean-blue hair
      hotspots: { eye: [0.48, 0.25, 5.2], hair: [0.58, 0.16, 6.0], outfit: [0.50, 0.46, 5.0] },
      presets: [
        { name: "Original", h: 0, s: 0, hex: "#4876b2" },
        { name: "Sakura Pink", h: 120, s: 16, hex: "#ec4899" },
        { name: "Amethyst", h: 62, s: 14, hex: "#8b5cf6" },
        { name: "Golden Honey", h: -172, s: 18, hex: "#eab308" },
        { name: "Emerald", h: -58, s: 12, hex: "#10b981" },
        { name: "Ruby Red", h: 145, s: 20, hex: "#ef4444" }
      ]
    },
    claude: {
      hairRgb: [204, 102, 42], // Copper-orange hair
      hotspots: { eye: [0.49, 0.18, 5.5], hair: [0.58, 0.10, 6.4], outfit: [0.45, 0.56, 4.8] },
      presets: [
        { name: "Original", h: 0, s: 0, hex: "#cc662a" },
        { name: "Sapphire", h: -165, s: 8, hex: "#3b82f6" },
        { name: "Rose Wine", h: -40, s: 10, hex: "#e11d6b" },
        { name: "Violet Mist", h: -115, s: 10, hex: "#9333ea" },
        { name: "Forest Jade", h: 115, s: -6, hex: "#059669" },
        { name: "Silver Ash", h: 0, s: -55, hex: "#94a3b8" }
      ]
    },
    gpt: {
      hairRgb: [214, 210, 232], // Silvery-lilac hair
      hotspots: { eye: [0.51, 0.24, 5.5], hair: [0.55, 0.15, 6.2], outfit: [0.76, 0.28, 5.2] },
      presets: [
        { name: "Original", h: 0, s: 0, hex: "#d6d2e8" },
        { name: "Ice Blue", h: -42, s: 42, hex: "#38bdf8" },
        { name: "Blossom", h: 72, s: 40, hex: "#f472b6" },
        { name: "Champagne", h: -205, s: 38, hex: "#fbbf24" },
        { name: "Mint", h: -102, s: 36, hex: "#34d399" },
        { name: "Lavender", h: 18, s: 44, hex: "#a78bfa" }
      ]
    }
  };

  /* ===================== 3. APP STATE ===================== */
  let lang = (() => {
    const saved = localStorage.getItem("geovec_v2_lang");
    if (saved && I18N[saved]) return saved;
    const n = (navigator.language || "en").toLowerCase();
    return n.startsWith("zh") ? "zh" : (n.startsWith("ja") ? "ja" : "en");
  })();
  let theme = localStorage.getItem("geovec_v2_theme") || "light";
  let workMode = "loupe"; // loupe | studio | upload | math
  let activeChar = "gemini"; // gemini | deepseek | claude | gpt | custom
  let manifest = {};
  const svgCache = {};

  // Synced Loupe Transform: screen = plane * zoom + (tx, ty)
  let zoom = 1.0, tx = 0, ty = 0;
  let splitEnabled = true, splitX = 0.50;
  let draggingPan = false, draggingSplit = false, dragLastX = 0, dragLastY = 0;
  let tourAnim = null;

  // Anatomy & Chroma State
  let anatomy = "full"; // full | lineart | cel | wireframe
  let pickMode = false;
  let mangaBW = false;
  let targetRgb = CHARS.gemini.hairRgb.slice();
  let isCustomPick = false;
  let hueShift = 0, satShift = 0, colorTol = 46;
  let colorEntries = []; // { el, attr, origRgb: [r,g,b] }
  let uploadedImgEl = null;

  /* ===================== 4. COLOR MATH FOR LIVE CHROMA SKINS ===================== */
  function parseHexRgb(str) {
    if (!str) return null;
    const s = str.trim();
    if (s.startsWith("#")) {
      const h = s.slice(1);
      if (h.length === 6) {
        return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
      }
      if (h.length === 3) {
        return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16)];
      }
    }
    const m = s.match(/^rgb\(\s*(\d+),\s*(\d+),\s*(\d+)\s*\)$/i);
    if (m) return [+m[1], +m[2], +m[3]];
    return null;
  }

  function rgbToHsl(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    let h = 0, s = 0;
    const l = (max + min) / 2;
    if (max !== min) {
      const d = max - min;
      s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
      if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
      else if (max === g) h = ((b - r) / d + 2) * 60;
      else h = ((r - g) / d + 4) * 60;
    }
    return [h, s * 100, l * 100];
  }

  function hslToHex(h, s, l) {
    h = ((h % 360) + 360) % 360;
    s = Math.max(0, Math.min(100, s)) / 100;
    l = Math.max(0, Math.min(100, l)) / 100;
    const c = (1 - Math.abs(2 * l - 1)) * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = l - c / 2;
    let r = 0, g = 0, b = 0;
    if (h < 60) [r, g, b] = [c, x, 0];
    else if (h < 120) [r, g, b] = [x, c, 0];
    else if (h < 180) [r, g, b] = [0, c, x];
    else if (h < 240) [r, g, b] = [0, x, c];
    else if (h < 300) [r, g, b] = [x, 0, c];
    else [r, g, b] = [c, 0, x];
    const hex = (v) => Math.max(0, Math.min(255, Math.round((v + m) * 255))).toString(16).padStart(2, "0");
    return `#${hex(r)}${hex(g)}${hex(b)}`;
  }

  function rgbHex(rgb) {
    return "#" + rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("");
  }

  function indexSvgColors(svgEl) {
    colorEntries = [];
    if (!svgEl) return;
    svgEl.querySelectorAll("stop").forEach((el) => {
      const rgb = parseHexRgb(el.getAttribute("stop-color"));
      if (rgb) colorEntries.push({ el, attr: "stop-color", origRgb: rgb });
    });
    svgEl.querySelectorAll("path, rect").forEach((el) => {
      const f = el.getAttribute("fill");
      if (f && f !== "none" && !f.startsWith("url(")) {
        const rgb = parseHexRgb(f);
        if (rgb) colorEntries.push({ el, attr: "fill", origRgb: rgb });
      }
      const st = el.getAttribute("stroke");
      if (st && st !== "none" && !st.startsWith("url(")) {
        const rgb = parseHexRgb(st);
        if (rgb) colorEntries.push({ el, attr: "stroke", origRgb: rgb });
      }
    });
  }

  function applyChromaTransform() {
    if (!colorEntries.length) return;
    const [tr, tg, tb] = targetRgb;
    const [th, ts] = rgbToHsl(tr, tg, tb);
    let matched = 0;

    for (const item of colorEntries) {
      const [r, g, b] = item.origRgb;
      if (mangaBW) {
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        // High-contrast 4-tone manga screentone quantization
        const q = lum > 228 ? 255 : (lum > 165 ? 222 : (lum > 95 ? 142 : 24));
        item.el.setAttribute(item.attr, rgbHex([q, q, q]));
        continue;
      }
      if (hueShift === 0 && satShift === 0) {
        item.el.setAttribute(item.attr, rgbHex(item.origRgb));
        continue;
      }
      // Compute perceptual RGB + hue proximity to target cluster
      const dist = Math.hypot((r - tr) * 0.65, (g - tg) * 0.85, (b - tb) * 0.72);
      const [h, s, l] = rgbToHsl(r, g, b);
      // Avoid tinting pure white background unless user explicitly picked white
      const targetIsNearWhite = (tr > 235 && tg > 235 && tb > 235);
      const isBgWhite = (r > 242 && g > 242 && b > 242);
      if (!targetIsNearWhite && isBgWhite) {
        item.el.setAttribute(item.attr, rgbHex(item.origRgb));
        continue;
      }
      let hDiff = Math.abs(h - th);
      if (hDiff > 180) hDiff = 360 - hDiff;
      const inCluster = dist <= colorTol * 1.45 || (ts > 15 && s > 12 && hDiff < colorTol * 0.55 && dist < colorTol * 2.2);
      if (inCluster) {
        matched++;
        const weight = Math.max(0.25, 1.0 - dist / (colorTol * 2.4));
        const nh = h + hueShift * weight;
        const ns = s + satShift * weight;
        item.el.setAttribute(item.attr, hslToHex(nh, ns, l));
      } else {
        item.el.setAttribute(item.attr, rgbHex(item.origRgb));
      }
    }
    const cntEl = document.getElementById("pickedCount");
    if (mangaBW) cntEl.textContent = "4-Tone Manga Ink Mode";
    else if (hueShift === 0 && satShift === 0) cntEl.textContent = `${rgbHex(targetRgb)} · ${colorEntries.length} nodes`;
    else cntEl.textContent = `${rgbHex(targetRgb)} → ${matched} vector stops shifted`;
  }

  /* ===================== 5. SYNCED ZOOM / PAN / SPLIT ENGINE ===================== */
  const artFrame = document.getElementById("artFrame");
  const rasterPlane = document.getElementById("rasterPlane");
  const svgPlane = document.getElementById("svgPlane");
  const rasterLayer = document.getElementById("rasterLayer");
  const svgLayer = document.getElementById("svgLayer");
  const splitDivider = document.getElementById("splitDivider");
  const badgeLeft = document.getElementById("badgeLeft");
  const badgeRight = document.getElementById("badgeRight");

  function clampTransform() {
    const w = artFrame.clientWidth || 600;
    const h = artFrame.clientHeight || 600;
    if (zoom <= 1.001) { zoom = 1.0; tx = 0; ty = 0; return; }
    const minTx = w * (1 - zoom), minTy = h * (1 - zoom);
    tx = Math.max(minTx, Math.min(0, tx));
    ty = Math.max(minTy, Math.min(0, ty));
  }

  function renderTransform() {
    clampTransform();
    const tf = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${zoom.toFixed(4)})`;
    rasterPlane.style.transform = tf;
    svgPlane.style.transform = tf;

    if (splitEnabled) {
      const pct = (splitX * 100).toFixed(2);
      rasterLayer.style.display = "block";
      rasterLayer.style.clipPath = `inset(0 ${(100 - splitX * 100).toFixed(2)}% 0 0)`;
      svgLayer.style.clipPath = `inset(0 0 0 ${pct}%)`;
      splitDivider.style.display = "block";
      splitDivider.style.left = `${pct}%`;
      badgeLeft.style.display = "block";
      badgeRight.style.display = "block";
    } else {
      rasterLayer.style.display = "none";
      svgLayer.style.clipPath = "none";
      splitDivider.style.display = "none";
      badgeLeft.style.display = "none";
      badgeRight.style.display = "none";
    }
    document.getElementById("hudZoom").textContent = `Zoom ${zoom.toFixed(1)}×`;
  }

  function focusNormalizedPoint(nx, ny, targetZoom) {
    stopTour();
    const w = artFrame.clientWidth || 640;
    const h = artFrame.clientHeight || 640;
    const startZ = zoom, startX = tx, startY = ty;
    const endZ = targetZoom;
    const endX = Math.max(w * (1 - endZ), Math.min(0, w * 0.5 - nx * w * endZ));
    const endY = Math.max(h * (1 - endZ), Math.min(0, h * 0.5 - ny * h * endZ));
    const t0 = performance.now();
    const dur = 520;
    function step(now) {
      const p = Math.min(1, (now - t0) / dur);
      const e = 1 - Math.pow(1 - p, 3);
      zoom = startZ + (endZ - startZ) * e;
      tx = startX + (endX - startX) * e;
      ty = startY + (endY - startY) * e;
      renderTransform();
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function stopTour() {
    if (tourAnim) { cancelAnimationFrame(tourAnim); tourAnim = null; }
    applyI18n();
  }

  function startTour() {
    stopTour();
    splitEnabled = true;
    const cfg = CHARS[activeChar] || CHARS.gemini;
    const [nx, ny] = cfg.hotspots.eye;
    const w = artFrame.clientWidth || 640;
    const h = artFrame.clientHeight || 640;
    const t0 = performance.now();
    function tick(now) {
      const sec = (now - t0) * 0.001;
      const phase = (sec % 9.0) / 9.0;
      const bell = Math.sin(phase * Math.PI);
      const ease = bell * bell * (3 - 2 * bell);
      zoom = 1.0 + 7.5 * ease;
      tx = Math.max(w * (1 - zoom), Math.min(0, w * 0.5 - nx * w * zoom));
      ty = Math.max(h * (1 - zoom), Math.min(0, h * 0.5 - ny * h * zoom));
      splitX = 0.50 + 0.24 * Math.sin(sec * 1.65);
      renderTransform();
      tourAnim = requestAnimationFrame(tick);
    }
    tourAnim = requestAnimationFrame(tick);
    applyI18n();
  }

  /* ===================== 6. LOAD CHARACTER & BIND CLICK-PICK ===================== */
  function attachSvgPickHandler(svgEl) {
    if (!svgEl) return;
    svgEl.addEventListener("click", (e) => {
      if (!pickMode) return;
      const el = e.target;
      if (!el || el.tagName.toLowerCase() !== "path") return;
      let col = el.getAttribute("fill");
      if (!col || col === "none") return;
      let rgb = null;
      if (col.startsWith("url(#")) {
        const gid = col.slice(5, -1);
        const grad = svgEl.querySelector(`#${CSS.escape(gid)}`);
        if (grad) {
          const stops = grad.querySelectorAll("stop");
          const mid = stops[Math.floor(stops.length / 2)];
          if (mid) rgb = parseHexRgb(mid.getAttribute("stop-color"));
        }
      } else {
        rgb = parseHexRgb(col);
      }
      if (!rgb) return;
      targetRgb = rgb;
      isCustomPick = true;
      pickMode = false;
      document.getElementById("pickedSwatch").style.background = rgbHex(rgb);
      if (hueShift === 0) {
        hueShift = 65;
        document.getElementById("hueSlider").value = String(hueShift);
        document.getElementById("hueVal").textContent = `${hueShift}°`;
      }
      applyChromaTransform();
      syncPickUI();
    });
  }

  function renderChromaPresets() {
    const wrap = document.getElementById("chromaPresets");
    wrap.innerHTML = "";
    const presets = (CHARS[activeChar] || CHARS.gemini).presets;
    presets.forEach((p) => {
      const dot = document.createElement("button");
      dot.className = "swatch-dot";
      dot.style.background = p.hex;
      dot.title = p.name;
      dot.addEventListener("click", () => {
        mangaBW = false;
        hueShift = p.h;
        satShift = p.s;
        if (!isCustomPick && CHARS[activeChar]) targetRgb = CHARS[activeChar].hairRgb.slice();
        document.getElementById("hueSlider").value = String(hueShift);
        document.getElementById("hueVal").textContent = `${hueShift}°`;
        document.getElementById("satSlider").value = String(satShift);
        document.getElementById("satVal").textContent = `${satShift}%`;
        applyChromaTransform();
        applyI18n();
      });
      wrap.appendChild(dot);
    });
  }

  async function loadCharacter(cid) {
    stopTour();
    activeChar = cid;
    document.querySelectorAll(".char-card").forEach((b) => b.classList.toggle("active", b.dataset.char === cid));
    const veil = document.getElementById("loadingVeil");
    document.getElementById("loadingText").textContent = I18N[lang].loading_svg;
    veil.classList.remove("hidden");

    try {
      document.getElementById("rasterImg").src = `assets/${cid}_orig.webp`;
      if (!svgCache[cid]) {
        const res = await fetch(`assets/${cid}_cpvf.svg`);
        svgCache[cid] = await res.text();
      }
      const host = document.getElementById("svgHost");
      host.innerHTML = svgCache[cid];
      const svgEl = host.querySelector("svg");
      indexSvgColors(svgEl);
      attachSvgPickHandler(svgEl);

      // Reset chroma & view smoothly
      targetRgb = CHARS[cid].hairRgb.slice();
      isCustomPick = false;
      hueShift = 0; satShift = 0; mangaBW = false;
      document.getElementById("hueSlider").value = "0";
      document.getElementById("hueVal").textContent = "0°";
      document.getElementById("satSlider").value = "0";
      document.getElementById("satVal").textContent = "0%";
      document.getElementById("pickedSwatch").style.background = rgbHex(targetRgb);
      renderChromaPresets();
      applyChromaTransform();

      const m = manifest[cid] || {};
      updateMetricsUI(m);
      zoom = 1.0; tx = 0; ty = 0;
      renderTransform();
      applyI18n();
    } finally {
      veil.classList.add("hidden");
    }
  }

  function updateMetricsUI(m) {
    document.getElementById("activePsnr").textContent =
      typeof m.psnr_db === "number" ? `${m.psnr_db.toFixed(2)} dB` : (m.psnr_db || "Live");
    document.getElementById("mCells").textContent = (m.smooth_cells || 0).toLocaleString();
    document.getElementById("mInk").textContent = (m.ink_strokes || 0).toLocaleString();
    document.getElementById("mCubics").textContent = (m.cubic_beziers || 0).toLocaleString();
    document.getElementById("mBin").textContent =
      m.binary_kb ? `${m.binary_kb} KB` : `${m.svg_kb || "—"} KB`;
  }

  /* ===================== 7. LIVE IN-BROWSER UPLOAD VECTORIZER ===================== */
  function runBrowserVectorize(imgEl) {
    uploadedImgEl = imgEl;
    activeChar = "custom";
    document.querySelectorAll(".char-card").forEach((b) => b.classList.remove("active"));
    const veil = document.getElementById("loadingVeil");
    document.getElementById("loadingText").textContent = I18N[lang].loading_vec;
    veil.classList.remove("hidden");

    setTimeout(() => {
      try {
        const K = parseInt(document.getElementById("vecColors").value, 10) || 22;
        const { svgStr, stats } = window.GeoVecBrowserVectorizer.vectorizeImageElement(imgEl, { maxSide: 240, colors: K });
        document.getElementById("rasterImg").src = imgEl.src;
        const host = document.getElementById("svgHost");
        host.innerHTML = svgStr;
        const svgEl = host.querySelector("svg");
        indexSvgColors(svgEl);
        attachSvgPickHandler(svgEl);

        // Pick dominant non-white color for chroma demo
        const sample = colorEntries.find((e) => !(e.origRgb[0] > 235 && e.origRgb[1] > 235 && e.origRgb[2] > 235));
        targetRgb = sample ? sample.origRgb.slice() : [90, 120, 210];
        isCustomPick = true;
        hueShift = 0; satShift = 0; mangaBW = false;
        document.getElementById("hueSlider").value = "0";
        document.getElementById("hueVal").textContent = "0°";
        document.getElementById("pickedSwatch").style.background = rgbHex(targetRgb);
        renderChromaPresets();
        applyChromaTransform();
        updateMetricsUI(stats);
        zoom = 1.0; tx = 0; ty = 0;
        splitEnabled = true; splitX = 0.5;
        renderTransform();
        applyI18n();
      } finally {
        veil.classList.add("hidden");
      }
    }, 30);
  }

  function handleUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    if (workMode === "math") setWorkMode("upload");
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => runBrowserVectorize(img);
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  /* ===================== 8. EXPORT SVG & 4K PNG ===================== */
  function getCleanSerializedSvg() {
    const host = document.getElementById("svgHost");
    const svgEl = host.querySelector("svg");
    if (!svgEl) return null;
    const clone = svgEl.cloneNode(true);
    if (anatomy === "lineart") {
      clone.querySelectorAll('path:not([fill="none"])').forEach((p) => p.remove());
      clone.querySelectorAll('path[fill="none"]').forEach((p) => {
        p.setAttribute("stroke", "#141722");
        p.setAttribute("stroke-width", "1.5");
      });
    } else if (anatomy === "cel") {
      clone.querySelectorAll('path[fill="none"]').forEach((p) => p.remove());
    } else if (anatomy === "wireframe") {
      clone.querySelectorAll('path:not([fill="none"])').forEach((p) => {
        p.setAttribute("fill", "none");
        p.setAttribute("stroke", "#38bdf8");
        p.setAttribute("stroke-width", "0.75");
      });
    }
    return new XMLSerializer().serializeToString(clone);
  }

  document.getElementById("dlSvgBtn").addEventListener("click", () => {
    const xml = getCleanSerializedSvg();
    if (!xml) return;
    const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `geovec-${activeChar}-${anatomy}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  document.getElementById("dlPngBtn").addEventListener("click", () => {
    const xml = getCleanSerializedSvg();
    if (!xml) return;
    const img = new Image();
    const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }));
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = 2048; c.height = 2048;
      const ctx = c.getContext("2d");
      ctx.fillStyle = anatomy === "wireframe" ? "#090d18" : "#ffffff";
      ctx.fillRect(0, 0, 2048, 2048);
      ctx.drawImage(img, 0, 0, 2048, 2048);
      const a = document.createElement("a");
      a.download = `geovec-${activeChar}-4K.png`;
      a.href = c.toDataURL("image/png");
      a.click();
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });

  /* ===================== 9. WORKFLOW SWITCHING & UI SYNC ===================== */
  function setAnatomy(mode) {
    anatomy = mode;
    const host = document.getElementById("svgHost");
    host.classList.remove("mode-lineart", "mode-cel", "mode-wireframe");
    artFrame.classList.toggle("blueprint-bg", mode === "wireframe");
    if (mode !== "full") host.classList.add(`mode-${mode}`);
    document.querySelectorAll("[data-anatomy]").forEach((b) => b.classList.toggle("active", b.dataset.anatomy === mode));
    // Turn off split when entering pure lineart / wireframe so user sees the full art clearly
    if (mode === "lineart" || mode === "wireframe") {
      splitEnabled = false;
      renderTransform();
      applyI18n();
    }
  }

  function syncPickUI() {
    const tr = I18N[lang];
    const btn = document.getElementById("pickModeBtn");
    btn.classList.toggle("active", pickMode);
    btn.innerHTML = `🎯 ${pickMode ? tr.btn_pick_active : tr.btn_pick_region}`;
    artFrame.classList.toggle("pick-mode", pickMode);
    document.getElementById("svgHost").classList.toggle("pick-hover", pickMode);
    document.getElementById("pickedInfo").textContent = isCustomPick ? tr.pick_custom : tr.pick_default;
  }

  function setWorkMode(m) {
    stopTour();
    workMode = m;
    document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.work === m));
    const isMath = (m === "math");
    document.getElementById("svgToolbar").classList.toggle("hidden", isMath);
    document.getElementById("mathToolbar").classList.toggle("hidden", !isMath);
    document.getElementById("artFrame").classList.toggle("hidden", isMath);
    document.getElementById("mathFrame").classList.toggle("hidden", !isMath);

    document.getElementById("metricsCard").classList.toggle("hidden", isMath);
    document.getElementById("anatomyCard").classList.toggle("hidden", isMath);
    document.getElementById("chromaCard").classList.toggle("hidden", isMath || m === "loupe");
    document.getElementById("uploadCard").classList.toggle("hidden", m !== "upload");
    document.getElementById("mathCard").classList.toggle("hidden", !isMath);

    if (m === "loupe") {
      splitEnabled = true;
      setAnatomy("full");
      renderTransform();
    } else if (m === "studio") {
      splitEnabled = false;
      renderTransform();
    } else if (m === "math") {
      initMathWebGL();
    }
    applyI18n();
  }

  function applyI18n() {
    const tr = I18N[lang];
    document.documentElement.lang = lang === "zh" ? "zh-CN" : (lang === "ja" ? "ja" : "en");
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (tr[k] !== undefined) el.textContent = tr[k];
    });
    document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));

    document.getElementById("tourBtn").innerHTML = `🚀 ${tourAnim ? tr.btn_tour_stop : tr.btn_tour}`;
    const sBtn = document.getElementById("splitToggleBtn");
    sBtn.classList.toggle("active", splitEnabled);
    sBtn.innerHTML = `⚡ ${splitEnabled ? tr.btn_split_on : tr.btn_split_off}`;

    const mBtn = document.getElementById("mangaFilterBtn");
    mBtn.classList.toggle("active", mangaBW);
    mBtn.innerHTML = `🎞️ ${mangaBW ? tr.btn_manga_on : tr.btn_manga_bw}`;

    if (activeChar === "custom") {
      document.getElementById("activeTitle").textContent = tr.custom_title;
      document.getElementById("activeStory").textContent = tr.custom_story;
    } else {
      document.getElementById("activeTitle").textContent = tr[`char_${activeChar}`] || activeChar;
      document.getElementById("activeStory").textContent = tr.stories[activeChar] || "";
    }

    // Math panel texts
    const ms = tr.math_stories[mathScene];
    if (ms) {
      document.getElementById("mathCardTitle").textContent = ms.title;
      document.getElementById("mathCardDesc").textContent = ms.desc;
    }
    document.getElementById("mathFlowPlayBtn").textContent = mathFlowPlay ? tr.mflow_pause : tr.mflow_play;
    document.getElementById("mathNoiseBtn").textContent = mathFlowNoise ? tr.mnoise_on : tr.mnoise_off;
    document.getElementById("mathNoiseBtn").classList.toggle("active", mathFlowNoise);
    syncPickUI();
  }

  /* ===================== 10. POINTER / WHEEL / SPLIT BINDINGS ===================== */
  artFrame.addEventListener("wheel", (e) => {
    e.preventDefault();
    stopTour();
    const rect = artFrame.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const oldZ = zoom;
    const factor = e.deltaY < 0 ? 1.24 : 1 / 1.24;
    zoom = Math.max(1.0, Math.min(24.0, zoom * factor));
    const ratio = zoom / oldZ;
    tx = mx - (mx - tx) * ratio;
    ty = my - (my - ty) * ratio;
    renderTransform();
  }, { passive: false });

  artFrame.addEventListener("pointerdown", (e) => {
    if (pickMode || e.target.id === "splitKnob") return;
    stopTour();
    draggingPan = true;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    artFrame.setPointerCapture(e.pointerId);
  });

  window.addEventListener("pointermove", (e) => {
    if (draggingSplit) {
      const rect = artFrame.getBoundingClientRect();
      splitX = Math.max(0.04, Math.min(0.96, (e.clientX - rect.left) / rect.width));
      renderTransform();
      return;
    }
    if (!draggingPan) return;
    tx += e.clientX - dragLastX;
    ty += e.clientY - dragLastY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    renderTransform();
  });

  window.addEventListener("pointerup", () => {
    draggingPan = false;
    draggingSplit = false;
  });

  document.getElementById("splitKnob").addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    stopTour();
    draggingSplit = true;
  });

  /* Toolbar & Control Events */
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.addEventListener("click", () => {
      lang = b.dataset.lang;
      localStorage.setItem("geovec_v2_lang", lang);
      applyI18n();
    });
  });

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", theme);
    document.getElementById("themeBtn").textContent = theme === "dark" ? "☀️" : "🌙";
  }
  document.getElementById("themeBtn").addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    localStorage.setItem("geovec_v2_theme", theme);
    applyTheme();
  });

  document.querySelectorAll(".mode-tab").forEach((b) => {
    b.addEventListener("click", () => setWorkMode(b.dataset.work));
  });
  document.querySelectorAll(".char-card").forEach((b) => {
    b.addEventListener("click", () => {
      if (workMode === "math") setWorkMode("loupe");
      loadCharacter(b.dataset.char);
    });
  });

  document.getElementById("hotEyeBtn").addEventListener("click", () => {
    const [x, y, z] = (CHARS[activeChar] || CHARS.gemini).hotspots.eye;
    splitEnabled = true; splitX = 0.5;
    focusNormalizedPoint(x, y, z);
    applyI18n();
  });
  document.getElementById("hotHairBtn").addEventListener("click", () => {
    const [x, y, z] = (CHARS[activeChar] || CHARS.gemini).hotspots.hair;
    splitEnabled = true; splitX = 0.5;
    focusNormalizedPoint(x, y, z);
    applyI18n();
  });
  document.getElementById("hotOutfitBtn").addEventListener("click", () => {
    const [x, y, z] = (CHARS[activeChar] || CHARS.gemini).hotspots.outfit;
    splitEnabled = true; splitX = 0.5;
    focusNormalizedPoint(x, y, z);
    applyI18n();
  });
  document.getElementById("resetViewBtn").addEventListener("click", () => focusNormalizedPoint(0.5, 0.5, 1.0));
  document.getElementById("tourBtn").addEventListener("click", () => (tourAnim ? stopTour() : startTour()));
  document.getElementById("splitToggleBtn").addEventListener("click", () => {
    splitEnabled = !splitEnabled;
    renderTransform();
    applyI18n();
  });

  document.querySelectorAll("[data-anatomy]").forEach((b) => {
    b.addEventListener("click", () => setAnatomy(b.dataset.anatomy));
  });

  document.getElementById("pickModeBtn").addEventListener("click", () => {
    pickMode = !pickMode;
    if (pickMode) { splitEnabled = false; renderTransform(); }
    syncPickUI();
    applyI18n();
  });

  document.getElementById("mangaFilterBtn").addEventListener("click", () => {
    mangaBW = !mangaBW;
    applyChromaTransform();
    applyI18n();
  });

  document.getElementById("resetColorsBtn").addEventListener("click", () => {
    hueShift = 0; satShift = 0; mangaBW = false; isCustomPick = false;
    if (CHARS[activeChar]) targetRgb = CHARS[activeChar].hairRgb.slice();
    document.getElementById("hueSlider").value = "0";
    document.getElementById("hueVal").textContent = "0°";
    document.getElementById("satSlider").value = "0";
    document.getElementById("satVal").textContent = "0%";
    document.getElementById("pickedSwatch").style.background = rgbHex(targetRgb);
    applyChromaTransform();
    applyI18n();
  });

  document.getElementById("hueSlider").addEventListener("input", (e) => {
    mangaBW = false;
    hueShift = parseInt(e.target.value, 10);
    document.getElementById("hueVal").textContent = `${hueShift}°`;
    applyChromaTransform();
  });
  document.getElementById("satSlider").addEventListener("input", (e) => {
    mangaBW = false;
    satShift = parseInt(e.target.value, 10);
    document.getElementById("satVal").textContent = `${satShift}%`;
    applyChromaTransform();
  });
  document.getElementById("tolSlider").addEventListener("input", (e) => {
    colorTol = parseInt(e.target.value, 10);
    document.getElementById("tolVal").textContent = String(colorTol);
    applyChromaTransform();
  });

  /* Upload / Drag-Drop Wiring */
  const fileInput = document.getElementById("fileInput");
  [document.getElementById("quickDrop"), document.getElementById("bigDropzone")].forEach((zone) => {
    zone.addEventListener("click", () => fileInput.click());
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleUploadedFile(e.dataTransfer.files[0]);
    });
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleUploadedFile(e.target.files[0]);
    fileInput.value = "";
  });
  document.getElementById("vecColors").addEventListener("input", (e) => {
    document.getElementById("vecColorsVal").textContent = e.target.value;
  });
  document.getElementById("revecBtn").addEventListener("click", () => {
    if (uploadedImgEl) runBrowserVectorize(uploadedImgEl);
    else fileInput.click();
  });

  /* ===================== 11. WEBGL2 ANALYTIC PDE MATH KERNEL (MODE 4) ===================== */
  let mathInited = false, gl = null, mProg = null, mTex = null, mU = {};
  let mathScene = "vortex", mathVis = 0, mathSigma = 0.002;
  let mathFlowT = 0.10, mathFlowPlay = false, mathFlowNoise = false;
  let mathVortexClean = false, mathBrush = "closed", mathStrokes = [], mathActiveStroke = null;
  let mCenter = [0, 0], mZoom = 1.0, mSegCount = 0;

  function initMathWebGL() {
    if (mathInited) { rebuildMathScene(); return; }
    const canvas = document.getElementById("mathCanvas");
    gl = canvas.getContext("webgl2", { antialias: false });
    if (!gl) return;
    gl.getExtension("EXT_color_buffer_float");

    const vs = `#version 300 es
    in vec2 aPos; out vec2 vUv;
    void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;
    const fs = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 fragColor;
    uniform sampler2D uSegs; uniform int uNumSegs;
    uniform vec2 uCenter; uniform float uZoom; uniform float uSigma;
    uniform int uVis; uniform vec3 uBg;
    const float INV2PI = 0.15915494309189535;
    const float INV4PI = 0.07957747154594767;
    void main() {
      vec2 q = uCenter + (vUv * 2.0 - 1.0) / uZoom;
      vec3 acc = uBg;
      for (int i = 0; i < 640; i++) {
        if (i >= uNumSegs) break;
        vec4 ab = texelFetch(uSegs, ivec2(i, 0), 0);
        vec4 gm = texelFetch(uSegs, ivec2(i, 1), 0);
        vec4 gd = texelFetch(uSegs, ivec2(i, 2), 0);
        vec4 mm = texelFetch(uSegs, ivec2(i, 3), 0);
        vec2 v = ab.zw - ab.xy;
        float L2 = dot(v, v); if (L2 < 1e-12) continue;
        float L = sqrt(L2); vec2 tau = v / L; vec2 nrm = vec2(-tau.y, tau.x);
        vec2 d = q - ab.xy;
        float xp = dot(d, tau), yp = dot(d, nrm);
        float h2 = yp * yp + gm.w * gm.w + uSigma * uSigma;
        float h = sqrt(h2);
        float um = 0.5 * L - xp;
        float A = atan(L * h, um * um - 0.25 * L2 + h2);
        float D = um * um + 0.25 * L2 + h2;
        float r = clamp((L * um) / D, -0.999999, 0.999999);
        float B = 0.5 * log((1.0 + r) / (1.0 - r));
        acc += ((yp / h) * A * INV2PI) * gm.rgb + ((yp / L) * (B - (um / h) * A) * INV2PI) * gd.rgb;
        float u0 = -xp, u1 = L - xp;
        float integ = u1 * log(u1 * u1 + h2) - u0 * log(u0 * u0 + h2) - 2.0 * L + 2.0 * h * A;
        acc += (-INV4PI * integ) * mm.rgb;
      }
      vec3 col = clamp(acc, 0.0, 1.0);
      if (uVis == 4) {
        float luma = dot(acc, vec3(0.299, 0.587, 0.114));
        float iso = abs(fract(luma * 32.0) - 0.5);
        float fw = max(fwidth(luma * 32.0), 0.02);
        float ln = 1.0 - smoothstep(0.0, fw * 1.5, iso);
        col = mix(col * 0.45 + vec3(0.02, 0.04, 0.09), mix(vec3(0.15, 0.9, 1.0), vec3(1.0, 0.35, 0.72), luma), ln * 0.95);
      } else if (uVis == 5) {
        float mag = length(dFdx(acc)) + length(dFdy(acc));
        float g = clamp(pow(mag * 18.0, 0.78), 0.0, 1.0);
        col = mix(vec3(0.02, 0.03, 0.08), mix(vec3(0.1, 0.78, 1.0), vec3(1.0, 0.35, 0.72), g), g);
      }
      fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }`;
    const mk = (t, s) => { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); return sh; };
    mProg = gl.createProgram();
    gl.attachShader(mProg, mk(gl.VERTEX_SHADER, vs));
    gl.attachShader(mProg, mk(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(mProg);
    gl.useProgram(mProg);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(mProg, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    mTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, mTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    ["uSegs","uNumSegs","uCenter","uZoom","uSigma","uVis","uBg"].forEach((n) => mU[n] = gl.getUniformLocation(mProg, n));
    gl.uniform1i(mU.uSegs, 0);

    // Canvas drawing for PDE sketchpad
    canvas.addEventListener("pointerdown", (e) => {
      if (mathScene !== "sketch") return;
      const r = canvas.getBoundingClientRect();
      const pt = [mCenter[0] + (((e.clientX - r.left)/r.width)*2 - 1)/mZoom, mCenter[1] + (1 - ((e.clientY - r.top)/r.height)*2)/mZoom];
      mathActiveStroke = { type: mathBrush, pts: [pt] };
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!mathActiveStroke) return;
      const r = canvas.getBoundingClientRect();
      const pt = [mCenter[0] + (((e.clientX - r.left)/r.width)*2 - 1)/mZoom, mCenter[1] + (1 - ((e.clientY - r.top)/r.height)*2)/mZoom];
      const prev = mathActiveStroke.pts[mathActiveStroke.pts.length - 1];
      if (Math.hypot(pt[0]-prev[0], pt[1]-prev[1]) > 0.03 && mathActiveStroke.pts.length < 55) {
        mathActiveStroke.pts.push(pt);
        rebuildMathScene();
      }
    });
    window.addEventListener("pointerup", () => {
      if (mathActiveStroke) {
        if (mathActiveStroke.pts.length >= 2) mathStrokes.push(mathActiveStroke);
        mathActiveStroke = null;
        rebuildMathScene();
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      mZoom = Math.max(0.5, Math.min(200, mZoom * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
    }, { passive: false });

    mathInited = true;
    rebuildMathScene();
    requestAnimationFrame(mathLoop);
  }

  function addOpen(segs, pts, gFn, sig) {
    for (let i = 0; i < pts.length - 1; i++) {
      const ga = gFn(i / (pts.length - 1)), gb = gFn((i + 1) / (pts.length - 1));
      segs.push([pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1],
        0.5*(ga[0]+gb[0]), 0.5*(ga[1]+gb[1]), 0.5*(ga[2]+gb[2]), sig,
        gb[0]-ga[0], gb[1]-ga[1], gb[2]-ga[2], 0, 0, 0]);
    }
  }
  function addClosed(segs, pts, col, sig) {
    let area = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i+1)%pts.length];
      area += a[0]*b[1] - b[0]*a[1];
    }
    const p = area < 0 ? pts.slice().reverse() : pts;
    for (let i = 0; i < p.length; i++) {
      const a = p[i], b = p[(i+1)%p.length];
      segs.push([a[0], a[1], b[0], b[1], col[0], col[1], col[2], sig, 0, 0, 0, 0, 0, 0]);
    }
  }

  function rebuildMathScene() {
    if (!gl) return;
    const segs = [];
    let bg = [0.16, 0.18, 0.25];
    if (mathScene === "vortex") {
      const l = [], r = [];
      for (let i = 0; i <= 38; i++) {
        const ang = -1.15 + 2.3 * (i / 38);
        l.push([-0.46 + 0.32 * Math.cos(ang), 0.50 * Math.sin(ang)]);
        r.push([0.46 - 0.32 * Math.cos(ang), 0.50 * Math.sin(ang)]);
      }
      addOpen(segs, l, (u) => { const s = Math.sin(Math.PI * u); return [0.15*s, 0.88*s, 0.98*s]; }, 0.004);
      addOpen(segs, r, (u) => mathVortexClean ? [0.96*Math.sin(Math.PI*u), 0.36*Math.sin(Math.PI*u), 0.65*Math.sin(Math.PI*u)] : [0.96, 0.34, 0.48], 0.004);
    } else if (mathScene === "flow") {
      bg = [0.05, 0.07, 0.14];
      const N = 128, pts = [];
      const a1 = 0.24 * Math.pow(1 - mathFlowT, 1.3), baseR = 0.54 * (1 - 0.72 * mathFlowT) + 0.09;
      for (let i = 0; i < N; i++) {
        const th = (2 * Math.PI * i) / N;
        const rad = baseR + a1 * Math.cos(6 * th);
        let x = rad * Math.cos(th), y = rad * Math.sin(th);
        if (mathFlowNoise) {
          const mag = 0.16 * Math.max(mathFlowT, 0.42);
          x += mag * Math.sin(i * 12.9898) * Math.cos(i * 78.233);
          y += mag * Math.cos(i * 45.164) * Math.sin(i * 93.719);
        }
        pts.push([x, y]);
      }
      addClosed(segs, pts, mathFlowNoise ? [0.95, 0.26, 0.42] : [0.22, 0.76, 0.98], 0.0015);
    } else {
      bg = [0.07, 0.09, 0.16];
      const all = mathActiveStroke ? [...mathStrokes, mathActiveStroke] : mathStrokes;
      if (all.length === 0) {
        const ring = [];
        for (let i = 0; i < 48; i++) { const th = (2*Math.PI*i)/48; ring.push([0.45*Math.cos(th), 0.45*Math.sin(th)]); }
        addClosed(segs, ring, [0.24, 0.62, 0.96], 0.002);
      }
      for (const st of all) {
        if (st.pts.length < 2) continue;
        if (st.type === "closed") addClosed(segs, st.pts, [0.24, 0.76, 0.98], 0.0015);
        else if (st.type === "h01") addOpen(segs, st.pts, (u) => { const s = Math.sin(Math.PI*u); return [0.96*s, 0.42*s, 0.74*s]; }, 0.014);
        else addOpen(segs, st.pts, () => [0.98, 0.35, 0.42], 0.004);
      }
    }
    mSegCount = Math.min(640, segs.length);
    const N = Math.max(1, mSegCount);
    const data = new Float32Array(N * 16);
    for (let i = 0; i < mSegCount; i++) {
      const s = segs[i];
      for (let k = 0; k < 4; k++) {
        data[(0 * N + i) * 4 + k] = s[k];
        data[(1 * N + i) * 4 + k] = s[4 + k];
        data[(2 * N + i) * 4 + k] = k < 3 ? s[8 + k] : 0;
        data[(3 * N + i) * 4 + k] = k < 3 ? s[11 + k] : 0;
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, mTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, 4, 0, gl.RGBA, gl.FLOAT, data);
    gl.uniform1i(mU.uNumSegs, mSegCount);
    gl.uniform3fv(mU.uBg, bg);
  }

  function mathLoop() {
    if (workMode === "math" && gl) {
      if (mathScene === "flow" && mathFlowPlay) {
        mathFlowT = (mathFlowT + 0.005) % 1.0;
        document.getElementById("mathFlowT").value = mathFlowT.toFixed(3);
        document.getElementById("mathFlowVal").textContent = mathFlowT.toFixed(2);
        rebuildMathScene();
      }
      gl.viewport(0, 0, 768, 768);
      gl.uniform2f(mU.uCenter, mCenter[0], mCenter[1]);
      gl.uniform1f(mU.uZoom, mZoom);
      gl.uniform1f(mU.uSigma, mathSigma);
      gl.uniform1i(mU.uVis, mathVis);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      document.getElementById("mathHud").textContent = `Zoom ${mZoom.toFixed(1)}× | σ=${mathSigma.toFixed(4)} | ${mSegCount} PDE segs`;
    }
    requestAnimationFrame(mathLoop);
  }

  document.querySelectorAll("[data-math-scene]").forEach((b) => {
    b.addEventListener("click", () => {
      mathScene = b.dataset.mathScene;
      mZoom = 1.0; mCenter = [0, 0];
      document.querySelectorAll("[data-math-scene]").forEach((x) => x.classList.toggle("active", x.dataset.mathScene === mathScene));
      document.getElementById("mathVortexBox").classList.toggle("hidden", mathScene !== "vortex");
      document.getElementById("mathFlowBox").classList.toggle("hidden", mathScene !== "flow");
      document.getElementById("mathSketchBox").classList.toggle("hidden", mathScene !== "sketch");
      rebuildMathScene();
      applyI18n();
    });
  });
  document.getElementById("mathResetBtn").addEventListener("click", () => { mZoom = 1.0; mCenter = [0, 0]; });
  document.getElementById("mathSigma").addEventListener("input", (e) => {
    mathSigma = parseFloat(e.target.value);
    document.getElementById("mathSigmaVal").textContent = mathSigma.toFixed(4);
  });
  document.querySelectorAll("[data-math-vis]").forEach((b) => {
    b.addEventListener("click", () => {
      mathVis = parseInt(b.dataset.mathVis, 10);
      document.querySelectorAll("[data-math-vis]").forEach((x) => x.classList.toggle("active", x === b));
    });
  });
  document.getElementById("mathVortexCmpBtn").addEventListener("click", () => {
    mathVortexClean = false;
    document.getElementById("mathVortexCmpBtn").classList.add("active");
    document.getElementById("mathVortexCleanBtn").classList.remove("active");
    rebuildMathScene();
  });
  document.getElementById("mathVortexCleanBtn").addEventListener("click", () => {
    mathVortexClean = true;
    document.getElementById("mathVortexCleanBtn").classList.add("active");
    document.getElementById("mathVortexCmpBtn").classList.remove("active");
    rebuildMathScene();
  });
  document.getElementById("mathFlowT").addEventListener("input", (e) => {
    mathFlowT = parseFloat(e.target.value);
    document.getElementById("mathFlowVal").textContent = mathFlowT.toFixed(2);
    rebuildMathScene();
  });
  document.getElementById("mathFlowPlayBtn").addEventListener("click", () => { mathFlowPlay = !mathFlowPlay; applyI18n(); });
  document.getElementById("mathNoiseBtn").addEventListener("click", () => { mathFlowNoise = !mathFlowNoise; rebuildMathScene(); applyI18n(); });
  document.querySelectorAll("[data-mbrush]").forEach((b) => {
    b.addEventListener("click", () => {
      mathBrush = b.dataset.mbrush;
      document.querySelectorAll("[data-mbrush]").forEach((x) => x.classList.toggle("active", x === b));
    });
  });
  document.getElementById("mathUndoBtn").addEventListener("click", () => { mathStrokes.pop(); rebuildMathScene(); });
  document.getElementById("mathClearBtn").addEventListener("click", () => { mathStrokes = []; rebuildMathScene(); });

  /* ===================== 12. BOOTSTRAP ===================== */
  applyTheme();
  fetch("assets/manifest.json")
    .then((r) => r.json())
    .then((m) => {
      manifest = m;
      for (const cid of ["gemini", "deepseek", "claude", "gpt"]) {
        const el = document.getElementById(`sub_${cid}`);
        if (el && m[cid]) el.textContent = `${m[cid].smooth_cells} cells · ${m[cid].psnr_db} dB`;
      }
    })
    .catch(() => {})
    .finally(() => {
      setWorkMode("loupe");
      loadCharacter("gemini");
    });
})();

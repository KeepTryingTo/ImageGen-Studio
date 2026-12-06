/* 图像生成（GAN）框架前端：训练 / 推理 / 部署 / 测试 + 数据/预处理/可视化/系统/代理/指标/学习 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const S = {
    options: null, tasks: [], uploads: { models: [], datasets: [],
      builtins: [], trained_weights: [] }, onnx: [], currentTaskId: null,
    trainTimer: null, testTaskId: null, testTimer: null, lastEpoch: -1,
    inferB64: null, visB64: null, inferResult: null, visResult: null,
    onnxB64: null, selectedOnnx: "", prepTaskId: null,
    prepTimer: null, logTimer: null, categories: [],
    currentCategory: "unconditional", currentMode: "train",
  };

  // ---------------------------------------------------------------- utils
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;")
      .replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  async function api(url, opts) {
    const res = await fetch(url, opts);
    let data = null;
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || res.statusText;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }
  let toastTimer = null;
  function toast(msg, err) {
    const el = $("toast");
    el.textContent = msg;
    el.className = "toast show" + (err ? " error" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = "toast"; }, 3400);
  }
  function num(id, d) {
    const v = $(id) ? $(id).value : "";
    if (v === "" || v === null) return d;
    const n = Number(v);
    return Number.isFinite(n) ? n : d;
  }
  function text(id) { return ($(id) ? $(id).value || "" : "").trim(); }
  function fmt(v, d) {
    if (v === null || v === undefined || v === "") return "-";
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d === undefined ? 3 : d) : String(v);
  }
  function fmtDuration(sec) {
    if (sec === null || sec === undefined || sec === "") return "--:--";
    const n = Number(sec);
    if (!Number.isFinite(n) || n < 0) return "--:--";
    const total = Math.round(n);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const mm = String(m).padStart(2, "0");
    const ss = String(s).padStart(2, "0");
    return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  }
  function downloadDataUrl(url, filename) {
    if (!url) return;
    const a = document.createElement("a");
    a.href = url; a.download = filename || "result.png";
    document.body.appendChild(a); a.click(); a.remove();
  }
  async function downloadZip(images, filename) {
    const res = await fetch("/api/data/images/zip", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ images }),
    });
    if (!res.ok) {
      let msg = "打包下载失败";
      try { msg = (await res.json()).detail || msg; } catch (e) { /* */ }
      throw new Error(msg);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename || "images.zip";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function fillSelect(sel, items) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    items.forEach((it) => {
      const o = document.createElement("option");
      o.value = it.value;
      o.textContent = it.label;
      sel.appendChild(o);
    });
    if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }
  function statusLabel(t) {
    const map = { pending: "等待中", queued: "排队中", running: "运行中",
      completed: "已完成", failed: "失败", stopped: "已暂停" };
    let s = map[t.status] || t.status || "";
    if (t.status === "queued" && t.queue_position) s += `（第${t.queue_position}位）`;
    return s;
  }
  function isActive(t) { return ["running", "queued", "pending"].includes(t.status); }
  function readFile(input, cb) {
    if (!input.files || !input.files.length) return;
    const r = new FileReader();
    r.onload = () => cb(r.result);
    r.readAsDataURL(input.files[0]);
  }
  async function uploadFile(url, file) {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(url, { method: "POST", body: fd });
    let data = null; try { data = await res.json(); } catch (e) { /* */ }
    if (!res.ok) throw new Error((data && (data.detail || data.message)) || res.statusText);
    return data;
  }

  // ---------------------------------------------------------------- nav
  function setupNav() {
    document.querySelectorAll("#mainNav .nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#mainNav .nav-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $("panel-" + btn.dataset.panel).classList.add("active");
        const p = btn.dataset.panel;
        if (p === "system") loadSystem();
        if (p === "data") refreshUploads();
        if (p === "preprocess") refreshPrepTasks();
        if (p === "visualize") { refreshUploads(); fillVisTasks(); }
        if (p === "metrics") loadMetricsInfo();
      });
    });
    document.querySelectorAll(".mode-switch .mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });
  }

  function setMode(mode) {
    S.currentMode = mode || "train";
    document.querySelectorAll(".mode-switch .mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === S.currentMode);
    });
    document.querySelectorAll("#panel-cv .mode-panel").forEach((p) => {
      p.classList.toggle("active", p.id === "mode-" + S.currentMode);
    });
    if (S.currentMode === "deploy") refreshOnnx();
  }

  function openCv() {
    const btn = document.querySelector('#mainNav .nav-btn[data-panel="cv"]');
    if (btn) btn.click();
  }

  const THEMES = ["light", "dark", "sepia", "navy"];

  function applyTheme(theme, persist) {
    if (!THEMES.includes(theme)) theme = "light";
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.style.colorScheme =
      (theme === "dark" || theme === "navy") ? "dark" : "light";
    const sel = $("themeSelect");
    if (sel) sel.value = theme;
    if (persist !== false) {
      try { localStorage.setItem("gan_theme", theme); } catch (e) { /* */ }
    }
    const t = S.tasks.find((x) => x.id === S.currentTaskId);
    if (t) {
      drawChart((t.live_history && t.live_history.length)
        ? t.live_history : (t.history || []));
    } else {
      drawChart([]);
    }
  }

  // ---------------------------------------------------------------- options
  async function loadOptions() {
    const opt = await api("/api/gan/options");
    S.options = opt;
    const algos = opt.algorithms || opt.models || [];
    fillSelect($("optimizerSelect"), (opt.optimizers || []).map((o) => ({ value: o, label: o })));
    fillSelect($("lossSelect"), (opt.losses || []).map((l) => ({ value: l.name, label: l.label })));
    fillSelect($("schedulerSelect"), (opt.schedulers || []).map((s) => ({ value: s.key, label: s.label })));
    const devs = (opt.devices || [{ id: "cpu", label: "CPU" }]);
    ["deviceSelect", "inferDeviceSelect", "testDeviceSelect"].forEach((id) => {
      fillSelect($(id), devs.map((d) => ({ value: d.id, label: d.label })));
    });
    $("deviceBadge").textContent =
      `${opt.cuda_available ? "CUDA 可用" : "CPU 模式"} · PyTorch ${opt.torch_version}`;
    buildCategories(algos);
    ["inferAlgorithmSelect", "deployAlgorithmSelect",
      "testAlgorithmSelect"].forEach((id) => {
      fillSelect($(id), algos.map((a) => ({
        value: a.name, label: `${a.label}${a.custom ? " · 自定义" : ""}` })));
      if ($("algorithmSelect").value) $(id).value = $("algorithmSelect").value;
    });
    renderLearning();
    loadMetricsInfo();
  }

  const ALGO_ALIASES = { fcgan: "gan" };

  function algoMeta(name) {
    const list = (S.options && (S.options.algorithms || S.options.models)) || [];
    let key = String(name == null ? "" : name);
    let meta = list.find((a) => a.name === key);
    if (!meta && ALGO_ALIASES[key.toLowerCase()]) {
      meta = list.find((a) => a.name === ALGO_ALIASES[key.toLowerCase()]);
    }
    return meta;
  }

  function categoryMeta(key) {
    return (S.categories || []).find((c) => c.key === key) ||
      ((S.options && S.options.categories) || []).find((c) => c.key === key);
  }

  function buildCategories(algos) {
    let cats = (S.options && S.options.categories) || [];
    if (!cats.length) {
      const group = (key, label, desc) => ({
        key, label, desc,
        algorithms: algos.filter((a) => a.category === key).map((a) => a.name),
        default_model: (algos.find((a) => a.category === key) || {}).name,
        datasets: [], default_dataset: "mnist",
      });
      cats = [
        group("unconditional", "无条件生成", "噪声 → 图像"),
        group("conditional", "有条件生成", "噪声 + 类别 → 指定类别图像"),
        group("reconstruction", "重构", "图像 → 潜在编码 → 重建"),
        group("translation", "风格迁移 / 图像翻译", "成对 / 无配对域转换"),
        group("coupled", "双域耦合生成", "噪声 → 两个域的耦合图像"),
        group("multidomain", "多域风格迁移", "图像 + 域标签 → 指定域图像"),
        group("text2img", "文本生成图像", "文本 → 图像"),
        group("diffusion", "Diffusion 扩散生成", "加噪 / 去噪扩散"),
        group("superres", "超分辨率", "低分辨率 → 高分辨率"),
      ].filter((c) => c.algorithms.length);
    }
    S.categories = cats;
    fillSelect($("cvTaskSelect"), cats.map((c) => ({ value: c.key, label: c.label })));
    const key = cats.some((c) => c.key === S.currentCategory)
      ? S.currentCategory : (cats[0] || {}).key;
    if (key) { $("cvTaskSelect").value = key; }
    onCategoryChange();
  }

  function populateAlgorithmSelect(cat) {
    const items = (cat.algorithms || []).map((n) => algoMeta(n))
      .filter(Boolean).map((a) => ({
        value: a.name, label: `${a.label}${a.custom ? " · 自定义" : ""}` }));
    fillSelect($("algorithmSelect"), items);
    const want = cat.default_model;
    if (want && [...$("algorithmSelect").options].some((o) => o.value === want)) {
      $("algorithmSelect").value = want;
    } else if (items.length) {
      $("algorithmSelect").value = items[0].value;
    }
  }

  function populateDatasetSelectForCategory(cat) {
    const allowed = cat.datasets || [];
    const items = ((S.options && S.options.datasets) || [])
      .filter((d) => !allowed.length || allowed.includes(d.key))
      .map((d) => ({ value: d.key, label: d.label }));
    fillSelect($("datasetSelect"), items);
    const want = cat.default_dataset;
    if (want && [...$("datasetSelect").options].some((o) => o.value === want)) {
      $("datasetSelect").value = want;
    }
  }

  function onCategoryChange() {
    S.currentCategory = $("cvTaskSelect").value;
    const cat = categoryMeta(S.currentCategory);
    $("cvTaskDesc").textContent = cat ? cat.desc : "";
    if (!cat) return;
    populateAlgorithmSelect(cat);
    ["inferAlgorithmSelect", "deployAlgorithmSelect",
      "testAlgorithmSelect"].forEach((id) => {
      if ($(id)) $(id).value = $("algorithmSelect").value;
    });
    populateDatasetSelectForCategory(cat);
    applyAlgorithmDefaults();
    updateAlgorithmDesc();
    const inferModes = { unconditional: "sample", conditional: "sample",
      reconstruction: "reconstruct", translation: "translate",
      coupled: "sample", multidomain: "translate", text2img: "sample",
      diffusion: "sample", superres: "superres" };
    $("inferMode").value = inferModes[cat.key] || "auto";
    const testDs = { unconditional: "mnist", conditional: "mnist",
      reconstruction: "mnist", translation: "paired", coupled: "cycle",
      multidomain: "mnist", text2img: "text2img", diffusion: "mnist",
      superres: "sr" };
    if ([...$("testDatasetSelect").options].some(
      (o) => o.value === testDs[cat.key])) {
      $("testDatasetSelect").value = testDs[cat.key];
    }
    populateWeightSelects();
  }

  function inferAlgoFromName(name) {
    const raw = String(name || "").toLowerCase();
    if (!raw) return "";
    if (raw.includes("fcgan")) return "gan";
    const algos = ((S.options && S.options.algorithms) || [])
      .map((a) => a.name)
      .sort((a, b) => b.length - a.length);
    for (const a of algos) {
      const key = a.toLowerCase();
      if (raw === key || raw.startsWith(key + "_") ||
          raw.includes("_" + key + "_") || raw.includes("-" + key + "-") ||
          raw.includes("_" + key + ".") || raw === key + ".pth" ||
          raw === key + ".pt" || raw === key + ".ckpt") {
        return a;
      }
    }
    return "";
  }

  function algoOfWeight(name) {
    return inferAlgoFromName(name);
  }

  function syncAlgorithmSelect(selectId, value, hintId, silent) {
    const algo = inferAlgoFromName(String(value || "").split(/[\\/]/).pop());
    if (algo && $(selectId)) {
      $(selectId).value = algo;
      if (!silent && hintId) {
        const meta = algoMeta(algo);
        $(hintId).textContent =
          `已从权重文件名识别算法：${meta ? meta.label : algo}（如不符请手动选择）`;
      }
    } else if (!silent && value && hintId) {
      $(hintId).textContent =
        "未从文件名识别算法，请在上方手动选择该权重训练时使用的算法";
    }
    return algo;
  }

  function syncInferAlgorithmFromWeight(value, silent) {
    return syncAlgorithmSelect("inferAlgorithmSelect", value,
      "inferWeightHint", silent);
  }

  function selectCategoryForModel(model) {
    const meta = algoMeta(model);
    if (!meta) return;
    if (S.currentCategory !== meta.category) {
      $("cvTaskSelect").value = meta.category;
      onCategoryChange();
    }
    const target = meta.name || model;
    if ($("algorithmSelect").value !== target &&
        [...$("algorithmSelect").options].some((o) => o.value === target)) {
      $("algorithmSelect").value = target;
      applyAlgorithmDefaults();
      updateAlgorithmDesc();
    }
  }

  function applyAlgorithmDefaults() {
    const meta = algoMeta($("algorithmSelect").value);
    if (!meta || !meta.defaults) return;
    const d = meta.defaults;
    const map = {
      latent_dim: "latentDim", img_size: "imgSize", channels: "channels",
      lr: "lr", batch_size: "batchSize", num_classes: "numClasses",
      scale: "scale", n_blocks: "nBlocks", n_res: "nRes",
      prog_channels: "progChannels", w_dim: "wDim", n_critic: "nCritic",
      lambda_gp: "lambdaGp", l1_weight: "l1Weight",
      lambda_cycle: "lambdaCycle", lambda_identity: "lambdaIdentity",
      content_weight: "contentWeight", adv_weight: "advWeight",
      perceptual_weight: "perceptualWeight", kl_weight: "klWeight",
      noise_std: "noiseStd", dropout: "dropout", ngf: "ngf", ndf: "ndf",
    };
    Object.keys(map).forEach((k) => {
      if (d[k] !== undefined && $(map[k])) $(map[k]).value = d[k];
    });
    if (d.progressive !== undefined) $("progressive").checked = !!d.progressive;
    const ds = $("datasetSelect");
    if (meta.kind === "img2img") {
      ds.value = meta.family === "cyclegan" ? "cycle" : "paired";
    } else if (meta.kind === "superres") {
      ds.value = "sr";
    } else if (meta.kind === "cogan") {
      ds.value = "cycle";
    } else if (meta.kind === "multidomain") {
      if (!["mnist", "cifar10", "folder"].includes(ds.value)) {
        ds.value = "mnist";
      }
    } else if (meta.kind === "text2img") {
      ds.value = "text2img";
    } else if (meta.kind === "diffusion") {
      if (meta.requires_text) {
        ds.value = "text2img";
      } else if (ds.value === "text2img") {
        ds.value = "mnist";
      }
    } else if (meta.kind === "conditional" && !["mnist", "cifar10"].includes(ds.value)) {
      ds.value = "mnist";
    }
    updateDatasetFields();
    ensureConvSize();
  }

  function ensureConvSize() {
    const meta = algoMeta($("algorithmSelect").value);
    if (!meta) return;
    if (String(meta.family || "").startsWith("text_")) {
      const s = Number($("imgSize").value) || 128;
      if (![64, 128, 256].includes(s)) $("imgSize").value = 64;
      return;
    }
    const needs = ["adv_conv", "wgangp", "cgan_cnn", "pix2pix",
      "cyclegan", "progan", "stylegan", "dualgan", "discogan",
      "cogan", "starganv2", "diffusion", "diffusion_latent",
      "diffusion_control"];
    if (!needs.includes(meta.family)) return;
    let s = Number($("imgSize").value) || 32;
    const valid = s >= 8 && s % 4 === 0 &&
      (((s / 4) & ((s / 4) - 1)) === 0);
    if (!valid) {
      s = s < 32 ? 32 : (s <= 64 ? 32 : 64);
      $("imgSize").value = s;
    }
    if (meta.family === "progan" || meta.family === "stylegan") {
      if (Number($("imgSize").value) < 32) $("imgSize").value = 32;
    }
  }

  const UNCOND_INPUT = {
    data: "仅图像（RGB 或灰度），无标签；图片放 images/ 下递归读取。",
    label: "不需要类别或文本标签。",
    gen: "随机噪声 z（latent_dim 维）→ 生成图像。",
  };
  const COND_INPUT = {
    data: "图像 + 类别标签（如 cat/dog 或 0/1/2）。",
    label: "类别标签，来自 images/<类别>/ 或 labels.csv（filename,label）；暂不支持文本描述（caption）。",
    gen: "随机噪声 z + 目标类别 label → 指定类别图像。",
  };
  const AE_INPUT = {
    data: "仅图像（RGB 或灰度），无标签。",
    label: "不需要类别或文本标签。",
    gen: "输入图像本身 → 编码 → 重建。",
  };
  const INPUT_FORMAT_BY_FAMILY = {
    adv_fc: UNCOND_INPUT, adv_conv: UNCOND_INPUT, wgangp: UNCOND_INPUT,
    progan: UNCOND_INPUT, stylegan: UNCOND_INPUT, adv_custom: UNCOND_INPUT,
    wgan_div: UNCOND_INPUT, softmax_gan: UNCOND_INPUT,
    cgan_fc: COND_INPUT, cgan_cnn: COND_INPUT,
    ae: AE_INPUT,
    cogan: {
      data: "两组图像域（A/B 未配对目录，或左右拼接成对图），两域可不同内容（如 MNIST / MNIST-M）。",
      label: "不需要类别或文本标签。",
      gen: "随机噪声 z → 同时生成两个域的耦合图像（共享噪声）。",
    },
    dualgan: {
      data: "两组图像域 A/B（未配对目录；也支持左右拼接成对图）。",
      label: "不需要一一配对或标签。",
      gen: "A→B / B→A 双向翻译 + 循环重建（WGAN-GP）。",
    },
    discogan: {
      data: "成对或双域图像 A/B（左右拼接，或 root/A、root/B 目录）。",
      label: "不需要一一配对或标签。",
      gen: "A↔B 双向翻译 + 循环/像素一致性。",
    },
    stargan: {
      data: "图像 + 域（类别）标签：类别子目录或 labels.csv。",
      label: "每张图一个域标签（整数或类别名）；不支持文本 caption。",
      gen: "输入图像 + 目标域标签 → 指定域图像（多域属性迁移）。",
    },
    starganv2: {
      data: "图像 + 域类别标签；风格由映射网络随机采样，无需参考图。",
      label: "每张图一个域标签；不支持文本 caption。",
      gen: "输入图像 + 目标域 + 风格向量 → 风格多样翻译。",
    },
    text_attn: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；词表由训练 captions 自动构建。",
      gen: "文本嵌入 + 噪声 → 多阶段图像（词级注意力）。",
    },
    text_stack: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；句子级条件。",
      gen: "句子嵌入 + 噪声 → 两/多阶段堆叠图像。",
    },
    text_df: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；词表自动构建。",
      gen: "文本仿射调制 DF-Block + 噪声 → 图像。",
    },
    text_style: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；文本映射为风格向量。",
      gen: "文本→风格 AdaIN 解码 + 噪声 → 图像。",
    },
    diffusion: {
      data: "仅图像（无标签）；可选类别标签条件。",
      label: "无需文本；类别数据集会作为条件（ADM 等）。",
      gen: "随机噪声 + 时间步 → UNet 预测噪声，DDPM/DDIM 反向去噪。",
    },
    diffusion_latent: {
      data: "图像（LDM/Stable Diffusion）；Stable/SDXL 使用文本-图像对。",
      label: "Stable Diffusion / SDXL 需要 captions 文本。",
      gen: "VAE 编码潜变量 → 潜空间 UNet 去噪 → VAE 解码。",
    },
    diffusion_control: {
      data: "图像 + 控制图（训练时自动从图像提取灰度/边缘）。",
      label: "无需类别/文本；控制图为边缘或线稿。",
      gen: "控制分支零卷积注入 UNet，按控制条件逐步去噪。",
    },
    aae: {
      data: "仅图像（RGB 或灰度），无标签。",
      label: "不需要类别或文本标签。",
      gen: "输入图像 → 编码到潜在空间；解码器输入潜在向量，并与先验做对抗。",
    },
    vae: {
      data: "仅图像（RGB 或灰度），无标签。",
      label: "不需要类别或文本标签。",
      gen: "输入图像 → 潜在分布（均值/方差）→ 重参数化重建。",
    },
    pix2pix: {
      data: "成对图像 A（输入）+ B（目标），同名或同序配对。",
      label: "不需要类别或文本标签。",
      gen: "输入图像 A → 目标图像 B（U-Net + PatchGAN）。",
    },
    cyclegan: {
      data: "两组无配对图像：A/ 与 B/ 两个域目录。",
      label: "不需要一一配对或标签。",
      gen: "A 域图像 ↔ B 域图像（双生成器双向转换）。",
    },
    srgan: {
      data: "高分辨率图像 HR/（可选 LR/）。",
      label: "不需要类别或文本标签。",
      gen: "低分辨率图像 patch → 高分辨率图像（2×/4×）。",
    },
  };
  const INPUT_FORMAT_BY_ALGO = {
    dae: {
      data: "仅图像（RGB 或灰度），无标签。",
      label: "不需要类别或文本标签。",
      gen: "加噪图像 → 编码 → 重建干净图像（目标为原图）。",
    },
    dropout_ae: {
      data: "仅图像（RGB 或灰度），无标签。",
      label: "不需要类别或文本标签。",
      gen: "输入图像本身 → 编码（带 Dropout）→ 重建。",
    },
    stable_diffusion: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；词表自动构建。",
      gen: "文本 + 潜空间噪声 → UNet 去噪 → VAE 解码。",
    },
    sdxl: {
      data: "图像 + 文本描述（captions.csv: filename,text）。",
      label: "文本 token；大容量 UNet 条件。",
      gen: "文本 + 潜空间噪声 → 大 UNet 去噪 → VAE 解码。",
    },
  };
  const INPUT_FORMAT_BY_KIND = {
    unconditional: UNCOND_INPUT, conditional: COND_INPUT,
    autoencoder: AE_INPUT,
    img2img: INPUT_FORMAT_BY_FAMILY.pix2pix,
    cogan: INPUT_FORMAT_BY_FAMILY.cogan,
    multidomain: INPUT_FORMAT_BY_FAMILY.stargan,
    text2img: INPUT_FORMAT_BY_FAMILY.text_attn,
    diffusion: INPUT_FORMAT_BY_FAMILY.diffusion,
    superres: INPUT_FORMAT_BY_FAMILY.srgan,
  };

  function algorithmInputFormat(meta) {
    if (!meta) return null;
    return INPUT_FORMAT_BY_ALGO[meta.name] ||
      INPUT_FORMAT_BY_FAMILY[meta.family] ||
      INPUT_FORMAT_BY_KIND[meta.kind] || UNCOND_INPUT;
  }

  function formatAlgoShape(meta) {
    const d = (meta && meta.defaults) || {};
    const ch = Number(d.channels || 0);
    const size = Number(d.img_size || 0);
    if (!ch && !size) {
      return "自动检测：通道数=1 为灰度，其余按 RGB 三通道；尺寸按数据集/算法自动。";
    }
    const chText = ch === 1 ? "单通道灰度"
      : ch === 3 ? "三通道 RGB" : `${ch} 通道`;
    const sizeText = size ? `${size}×${size}` : "尺寸自动";
    let out = `${chText}，${sizeText}`;
    if (ch && size) out += `（C×H×W = ${ch}×${size}×${size}）`;
    if (meta.family === "srgan" && size) {
      const s = Number(d.scale || 4);
      const lr = Math.max(4, Math.round(size / s));
      out += `；LR ${lr}×${lr}（scale=${s}）`;
    }
    return out;
  }

  function updateAlgorithmDesc() {
    const meta = algoMeta($("algorithmSelect").value);
    $("algorithmDesc").textContent = meta ? `${meta.desc}（${meta.kind}）` : "";
    const fmt = algorithmInputFormat(meta);
    const setText = (id, value) => {
      const el = $(id);
      if (el) el.textContent = value || "-";
    };
    setText("algoInputData", fmt && fmt.data);
    setText("algoInputShape", meta ? formatAlgoShape(meta) : "");
    setText("algoInputLabel", fmt && fmt.label);
    setText("algoInputGen", fmt && fmt.gen);
    setText("algoInputKind", meta
      ? `${meta.label} · ${meta.kind}${meta.family ? " / " + meta.family : ""}`
      : "");
  }

  function updateDatasetHint() {
    const key = $("datasetSelect").value;
    const ds = ((S.options && S.options.datasets) || []).find((d) => d.key === key);
    $("datasetHint").textContent = ds ? (ds.note || "") : "";
  }

  function updateDatasetFields() {
    const key = $("datasetSelect").value;
    const needPath = ["folder", "paired", "cycle", "sr",
      "text2img"].includes(key);
    $("folderFields").style.display = needPath ? "" : "none";
    $("datasetBField").style.display = key === "cycle" ? "" : "none";
    const preset = ((S.options && S.options.datasets) || []).find((d) => d.key === key);
    if (preset) {
      if (preset.img_size) $("imgSize").value = preset.img_size;
      if (preset.channels !== undefined) $("channels").value = preset.channels;
    }
    if (key === "sr") {
      const sc = Number($("scale").value) || 4;
      if (Number($("imgSize").value) % sc) $("imgSize").value = Math.max(sc, Math.round(Number($("imgSize").value) / sc) * sc);
    }
    updateDatasetHint();
    ensureConvSize();
  }

  // ---------------------------------------------------------------- uploads / weights
  function populateWeightSelects() {
    if (!S.options) return;
    const cat = categoryMeta(S.currentCategory);
    const allowed = new Set((cat && cat.algorithms) || []);
    // 推理/测试/部署的主权重只列正向生成器（CycleGAN B→A 由 which 控制）
    const trained = (S.options.trained_weights || [])
      .filter((w) => w.role === "gen")
      .filter((w) => !allowed.size || allowed.has(algoOfWeight(w.name)));
    const uploaded = (S.uploads.models || []);
    const items = [];
    const seen = new Set();
    trained.forEach((w) => {
      if (seen.has(w.path)) return; seen.add(w.path);
      items.push({ value: w.path, label: `${w.run} / ${w.name}` });
    });
    uploaded.forEach((w) => {
      if (seen.has(w.path)) return; seen.add(w.path);
      items.push({ value: w.path, label: `上传 / ${w.name}` });
    });
    const resumeItems = items.filter((it) => /_last\.pth$/i.test(it.value));
    ["initWeightSelect", "inferWeightSelect", "walkWeightSelect",
      "deployWeightSelect", "testWeightSelect"].forEach((id) => {
      const sel = $(id); if (!sel) return;
      const firstLabel = id === "initWeightSelect"
        ? "— 不使用 —" : "— 选择权重 —";
      fillSelect(sel, [{ value: "", label: firstLabel }].concat(items));
    });
    // 续训只接受 *_last.pth（需成对/完整角色，后端会再次校验）
    fillSelect($("resumeWeightSelect"),
      [{ value: "", label: "— 不使用 —" }].concat(resumeItems));
  }

  function populateDatasetSelects() {
    const ds = S.uploads.datasets || [];
    const uploadItems = ds.map((d) => ({
      value: d.name, label: `${d.name}（${d.num_images} 张）` }));
    const uploadList = [{ value: "", label: "— 选择已上传数据集 —" }]
      .concat(uploadItems);
    const builtinItems = (S.uploads.builtins || []).map((b) => ({
      value: "builtin:" + b.key,
      label: `内置 ${b.label}（${b.downloaded ? "已下载" : "未下载"}）`,
    }));
    const allList = [{ value: "", label: "— 选择数据集 —" }]
      .concat(uploadItems).concat(builtinItems);
    fillSelect($("uploadedDatasetSelect"), uploadList);
    fillSelect($("inferFolderSelect"), uploadList);
    fillSelect($("prepSourceSelect"), uploadList);
    fillSelect($("treeDatasetSelect"), allList);
    fillSelect($("visDatasetSelect"), allList);
    fillSelect($("formatDatasetSelect"), allList);
    renderDatasetTable();
    renderBuiltinTable();
    renderWeightTable();
    fillVisTasks();
  }

  async function refreshUploads() {
    try {
      S.uploads = await api("/api/uploads");
    } catch (e) {
      S.uploads = { models: [], datasets: [], builtins: [],
        trained_weights: [] };
    }
    if (S.options) {
      S.options.uploads = { datasets: S.uploads.datasets, weights: S.uploads.models };
      S.options.trained_weights = (S.uploads.trained_weights || [])
        .filter((w) => ["gen", "gen_ba"].includes(w.role));
    }
    populateWeightSelects();
    populateDatasetSelects();
  }

  function renderDatasetTable() {
    const body = $("datasetTableBody");
    const ds = S.uploads.datasets || [];
    if (!ds.length) {
      body.innerHTML = '<tr><td colspan="4" class="empty">暂无上传数据集</td></tr>';
      syncBatchSelection("ds");
      return;
    }
    body.innerHTML = ds.map((d) => `<tr>
      <td><input type="checkbox" class="ds-check" value="${esc(d.name)}"></td>
      <td>${esc(d.name)}</td><td>${d.num_images != null ? d.num_images : "-"}</td>
      <td class="row">
        <a class="btn small" href="/api/data/download/${encodeURIComponent(d.name)}">下载</a>
        <button class="btn small danger" data-del-ds="${esc(d.name)}">删除</button>
      </td></tr>`).join("");
    body.querySelectorAll("[data-del-ds]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm(`删除数据集 ${b.dataset.delDs}？`)) return;
      try {
        await api(`/api/upload/dataset/${encodeURIComponent(b.dataset.delDs)}`, { method: "DELETE" });
        toast("数据集已删除"); await refreshUploads();
      } catch (e) { toast(e.message, true); }
    }));
    body.querySelectorAll(".ds-check").forEach((c) =>
      c.addEventListener("change", () => syncBatchSelection("ds")));
    syncBatchSelection("ds");
  }

  function renderBuiltinTable() {
    const body = $("builtinTableBody");
    if (!body) return;
    const list = S.uploads.builtins || [];
    if (!list.length) {
      body.innerHTML = '<tr><td colspan="6" class="empty">暂无内置数据集</td></tr>';
      syncBatchSelection("builtin");
      return;
    }
    body.innerHTML = list.map((b) => `<tr>
      <td><input type="checkbox" class="builtin-check" value="${esc(b.key)}"
        ${b.downloaded ? "" : "disabled"}></td>
      <td>${esc(b.label)}</td>
      <td><span class="pill ${b.downloaded ? "completed" : "stopped"}">
        ${b.downloaded ? "已下载" : "未下载"}</span></td>
      <td>${b.num_classes || "-"}${b.classes && b.classes.length ? `（${esc(b.classes.slice(0, 5).join(", "))}${b.classes.length > 5 ? "…" : ""}）` : ""}</td>
      <td>${b.img_size || "-"}×${b.img_size || "-"} / ${b.channels || "-"} ch</td>
      <td class="row">
        <button class="btn small" data-builtin-browse="${esc(b.key)}">浏览目录</button>
        <button class="btn small" data-builtin-preview="${esc(b.key)}">预览样本</button>
        ${b.downloaded ? `<button class="btn small danger" data-builtin-delete="${esc(b.key)}">删除缓存</button>` : ""}
      </td></tr>`).join("");
    body.querySelectorAll("[data-builtin-browse]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("treeDatasetSelect").value = "builtin:" + btn.dataset.builtinBrowse;
        browseTree();
      });
    });
    body.querySelectorAll("[data-builtin-preview]").forEach((btn) => {
      btn.addEventListener("click", () => loadBuiltinPreview(btn.dataset.builtinPreview));
    });
    body.querySelectorAll("[data-builtin-delete]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const key = btn.dataset.builtinDelete;
        const label = btn.closest("tr").querySelectorAll("td")[1].textContent;
        if (!confirm(`删除内置数据集 ${label.trim()} 的本地缓存？下次使用会重新下载`)) return;
        try {
          await api(`/api/data/builtin/${encodeURIComponent(key)}`, { method: "DELETE" });
          $("builtinPreview").innerHTML = "";
          toast("缓存已删除");
          await refreshUploads();
        } catch (e) { toast(e.message, true); }
      });
    });
    body.querySelectorAll(".builtin-check").forEach((c) =>
      c.addEventListener("change", () => syncBatchSelection("builtin")));
    syncBatchSelection("builtin");
  }

  async function loadBuiltinPreview(key) {
    const box = $("builtinPreview");
    if (!box) return;
    try {
      const r = await api(`/api/data/preview?path=builtin:${encodeURIComponent(key)}&n=12`);
      box.innerHTML = (r.images || []).map((im) => `
        <figure><img src="${im.b64}" alt="${esc(im.name)}">
        <figcaption>${esc(im.class_name || im.name)}</figcaption></figure>`).join("")
        || '<div class="empty">没有样本</div>';
    } catch (e) {
      box.innerHTML = `<div class="empty">${esc(e.message)}</div>`;
      toast(e.message, true);
    }
  }

  async function analyzeDatasetFormat() {
    const path = $("formatDatasetSelect").value;
    if (!path) { toast("请选择数据集", true); return; }
    const box = $("formatResult");
    box.innerHTML = '<div class="hint">检测中…</div>';
    try {
      const r = await api(`/api/data/analyze?path=${encodeURIComponent(path)}`);
      const cls = (r.classes || []).join("、");
      const rows = [
        ["任务类型", r.task],
        ["目录结构", r.layout],
        ["统一格式", r.unified ? "是" : "否（建议按下方结构整理）"],
        ["图片数量", r.num_images == null ? "内置数据集" : r.num_images],
        ["类别", r.task === "conditional"
          ? `${r.num_classes} 类${cls ? "：" + cls : ""}` : "-"],
        ["图像尺寸", r.image_size && r.image_size[0]
          ? `${r.image_size[0]}×${r.image_size[1]}` : "自动"],
        ["通道", r.channels || "自动"],
        ["推荐结构", (r.expected && r.expected.required || []).join("；")],
        ["说明", (r.expected && r.expected.note) || ""],
        ["检测建议", (r.notes || []).join("；") || "结构符合当前任务的统一格式"],
      ];
      box.innerHTML = rows.map(([k, v]) =>
        `<div class="kv-row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("");
    } catch (e) {
      box.innerHTML = `<div class="hint">${esc(e.message)}</div>`;
      toast(e.message, true);
    }
  }

  function renderWeightTable() {
    const body = $("weightTableBody");
    const rows = [];
    (S.uploads.models || []).forEach((w) => rows.push({
      name: w.name, run: "上传", role: "upload", size: w.size_mb,
      del: true, path: w.path }));
    (S.uploads.trained_weights || []).forEach((w) => rows.push({
      name: w.name, run: w.run, role: w.role, size: w.size_mb,
      del: false, path: w.path }));
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="6" class="empty">暂无权重</td></tr>';
      syncBatchSelection("weight");
      return;
    }
    body.innerHTML = rows.map((r) => `<tr>
      <td><input type="checkbox" class="weight-check" value="${esc(r.path)}"></td>
      <td title="${esc(r.path)}">${esc(r.name)}</td><td>${esc(r.run)}</td>
      <td>${esc(r.role)}</td><td>${r.size != null ? r.size + " MB" : "-"}</td>
      <td class="row">
        <a class="btn small" href="/api/weights/download?path=${encodeURIComponent(r.path)}" download>下载</a>
        <button class="btn small danger" data-del-weight="${esc(r.path)}" data-del-name="${esc(r.name)}">删除</button>
      </td>
    </tr>`).join("");
    body.querySelectorAll("[data-del-weight]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm(`删除权重 ${b.dataset.delName}？不可恢复`)) return;
      try {
        await api(`/api/weights?path=${encodeURIComponent(b.dataset.delWeight)}`, { method: "DELETE" });
        toast("权重已删除");
        await refreshUploads();
        await refreshTasks();
      } catch (e) { toast(e.message, true); }
    }));
    body.querySelectorAll(".weight-check").forEach((c) =>
      c.addEventListener("change", () => syncBatchSelection("weight")));
    syncBatchSelection("weight");
  }

  // ---------------------------------------------------------------- batch delete
  const BATCH_TABLES = {
    ds: { body: "datasetTableBody", item: ".ds-check",
      btn: "btnBatchDeleteDatasets", all: "dsSelectAll", hint: "dsSelectedHint" },
    weight: { body: "weightTableBody", item: ".weight-check",
      btn: "btnBatchDeleteWeights", all: "weightSelectAll", hint: "weightSelectedHint" },
    builtin: { body: "builtinTableBody", item: ".builtin-check",
      btn: "btnBatchDeleteBuiltin", all: "builtinSelectAll", hint: "builtinSelectedHint" },
  };

  function syncBatchSelection(kind) {
    const cfg = BATCH_TABLES[kind];
    if (!cfg) return [];
    const checks = Array.from(
      document.querySelectorAll(`#${cfg.body} ${cfg.item}`))
      .filter((c) => !c.disabled);
    const picked = checks.filter((c) => c.checked);
    const btn = $(cfg.btn); if (btn) btn.disabled = !picked.length;
    const all = $(cfg.all);
    if (all) {
      all.checked = checks.length > 0 && picked.length === checks.length;
      all.indeterminate = picked.length > 0 && picked.length < checks.length;
    }
    const hint = $(cfg.hint);
    if (hint) hint.textContent = picked.length ? `已选 ${picked.length} 项` : "";
    return picked;
  }

  function setBatchAll(kind, checked) {
    const cfg = BATCH_TABLES[kind];
    if (!cfg) return;
    document.querySelectorAll(`#${cfg.body} ${cfg.item}`).forEach((c) => {
      if (!c.disabled) c.checked = checked;
    });
    syncBatchSelection(kind);
  }

  async function postBatchDelete(url, payload, label) {
    try {
      const r = await api(url, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const okN = (r.deleted || []).length;
      const failed = r.failed || [];
      if (failed.length) {
        toast(`${label}：成功 ${okN} 项，失败 ${failed.length} 项（${failed[0].error}）`, true);
      } else {
        toast(`${label}：已删除 ${okN} 项`);
      }
      return { okN, failed };
    } catch (e) { toast(e.message, true); return null; }
  }

  async function batchDeleteDatasets() {
    const picked = syncBatchSelection("ds").map((c) => c.value);
    if (!picked.length) return;
    if (!confirm(`删除选中的 ${picked.length} 个数据集？不可恢复`)) return;
    $("btnBatchDeleteDatasets").disabled = true;
    try { await postBatchDelete("/api/upload/datasets/delete", { names: picked }, "数据集"); }
    finally { await refreshUploads(); }
  }

  async function batchDeleteWeights() {
    const picked = syncBatchSelection("weight").map((c) => c.value);
    if (!picked.length) return;
    if (!confirm(`删除选中的 ${picked.length} 个权重？不可恢复`)) return;
    $("btnBatchDeleteWeights").disabled = true;
    try { await postBatchDelete("/api/weights/delete", { paths: picked }, "权重"); }
    finally { await refreshUploads(); await refreshTasks(); }
  }

  async function batchDeleteBuiltin() {
    const picked = syncBatchSelection("builtin").map((c) => c.value);
    if (!picked.length) return;
    if (!confirm(`删除选中的 ${picked.length} 个内置数据集本地缓存？下次使用会重新下载`)) return;
    $("btnBatchDeleteBuiltin").disabled = true;
    try { await postBatchDelete("/api/data/builtins/delete", { keys: picked }, "内置数据集缓存"); }
    finally {
      $("builtinPreview").innerHTML = "";
      await refreshUploads();
    }
  }

  // ---------------------------------------------------------------- train
  function collectTrain() {
    const body = {
      task: "gan_image", model: $("algorithmSelect").value,
      dataset: $("datasetSelect").value,
      dataset_path: text("datasetPath") || null,
      dataset_path_b: text("datasetPathB") || null,
      run_name: text("runName") || null, device: $("deviceSelect").value,
      epochs: num("epochs", 20), batch_size: num("batchSize", 64),
      lr: num("lr", 2e-4), g_lr: num("gLr", 0), d_lr: num("dLr", 0),
      latent_dim: num("latentDim", 100), img_size: num("imgSize", 0),
      channels: num("channels", 0), num_classes: num("numClasses", 10),
      optimizer: $("optimizerSelect").value, loss: $("lossSelect").value,
      scheduler: $("schedulerSelect").value, momentum: num("momentum", 0.9),
      weight_decay: num("weightDecay", 0), seed: num("seed", 42),
      augment: $("augment").checked, sample_every: num("sampleEvery", 1),
      num_samples: num("numSamples", 16), ngf: num("ngf", 64),
      ndf: num("ndf", 64), scale: num("scale", 4), n_blocks: num("nBlocks", 8),
      n_res: num("nRes", 6), prog_channels: num("progChannels", 64),
      w_dim: num("wDim", 128), n_critic: num("nCritic", 5),
      lambda_gp: num("lambdaGp", 10), l1_weight: num("l1Weight", 100),
      lambda_cycle: num("lambdaCycle", 10), lambda_identity: num("lambdaIdentity", 5),
      content_weight: num("contentWeight", 1), adv_weight: num("advWeight", 0.001),
      perceptual_weight: num("perceptualWeight", 0), kl_weight: num("klWeight", 1),
      noise_std: num("noiseStd", 0.3), dropout: num("dropout", 0.2),
      progressive: $("progressive").checked,
      weight_path: $("initWeightSelect").value || null,
      resume_weight: $("resumeWeightSelect").value || null, resume: false,
    };
    if (!body.dataset_path) delete body.dataset_path;
    if (!body.dataset_path_b) delete body.dataset_path_b;
    if (!body.weight_path) delete body.weight_path;
    if (!body.resume_weight) delete body.resume_weight;
    return body;
  }

  async function startTrain() {
    const body = collectTrain();
    if (["folder", "paired", "cycle", "sr", "text2img"].includes(body.dataset) && !body.dataset_path) {
      toast("该数据集类型需要目录", true); return;
    }
    try {
      const r = await api("/api/gan/train", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      await refreshTasks();
      if (Number(r.queue_position) > 0) {
        // 排队任务不抢占当前正在训练任务的实时可视化
        await keepRunningVisible();
        toast(`已加入训练队列（第 ${r.queue_position} 位）`);
      } else {
        S.currentTaskId = r.task_id; S.lastEpoch = -1;
        clearTrainUI(); startTrainPolling(r.task_id);
        toast(`训练任务已创建：${r.name}`);
      }
    } catch (e) { toast("启动失败: " + e.message, true); }
  }

  function runningTraining() {
    return S.tasks.find((t) =>
      t.kind === "gan_train" && t.status === "running") || null;
  }

  async function keepRunningVisible() {
    const running = runningTraining();
    if (!running || running.id === S.currentTaskId) return;
    // 当前若展示的是排队/已结束任务，切回正在训练的任务，保证实时可视化连续
    await viewTask(running.id);
  }

  function startTrainPolling(id) {
    stopTrainPolling();
    S.currentTaskId = id; $("btnStopTrain").disabled = false;
    pollTrain(); S.trainTimer = setInterval(pollTrain, 1500);
  }
  function stopTrainPolling() {
    if (S.trainTimer) clearInterval(S.trainTimer);
    S.trainTimer = null; $("btnStopTrain").disabled = true;
  }
  async function pollTrain() {
    if (!S.currentTaskId) return;
    try {
      const t = await api(`/api/gan/train/tasks/${S.currentTaskId}`);
      updateTrainUI(t);
      const log = await api(`/api/gan/train/tasks/${S.currentTaskId}/log?tail=140`);
      const box = $("trainLog");
      const down = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
      box.textContent = log.log || "（暂无日志）";
      if (down) box.scrollTop = box.scrollHeight;
      if (t.epoch && t.epoch !== S.lastEpoch) {
        S.lastEpoch = t.epoch; loadGallery(S.currentTaskId);
      }
      if (isActive(t)) {
        S.queueTicker = (S.queueTicker || 0) + 1;
        if (S.queueTicker % 4 === 0) refreshTasks();
      }
      if (!isActive(t)) {
        stopTrainPolling();
        await refreshTasks();
        await keepRunningVisible();
        loadGallery(S.currentTaskId);
      }
    } catch (e) { stopTrainPolling(); toast(e.message, true); }
  }


  function renderQueue() {
    const el = $("queueInfo");
    if (!el) return;
    const train = S.tasks.filter((t) => t.kind === "gan_train");
    const running = train.find((t) => t.status === "running");
    const queued = train
      .filter((t) => ["queued", "pending"].includes(t.status))
      .sort((a, b) => (Number(a.queue_position) || 9999) -
        (Number(b.queue_position) || 9999));
    if (!running && !queued.length) {
      el.innerHTML = '<span class="hint">训练队列空闲（训练任务串行执行）</span>';
      return;
    }
    const parts = [];
    if (running) {
      parts.push(`<span class="queue-chip running">运行中 · ${esc(running.name)}` +
        ` · ${running.epoch || 0}/${running.total_epochs || 0}</span>`);
    }
    queued.forEach((t, i) => {
      parts.push(`<span class="queue-chip queued">#${t.queue_position || i + 1}` +
        ` ${esc(t.name)}</span>`);
    });
    el.innerHTML = parts.join("");
  }

  function clearTrainUI() {
    $("trainStatus").textContent = "尚未开始训练";
    $("trainProgress").style.width = "0%";
    $("trainTiming").innerHTML =
      '<span>已运行 <b>--:--</b></span><span>预计剩余 <b>计算中</b></span>';
    $("trainMetrics").innerHTML = "";
    $("trainLog").textContent = "训练日志将显示在这里…";
    $("galleryLatest").style.display = "none";
    $("galleryEmpty").style.display = "";
    $("galleryStrip").innerHTML = "";
    drawChart([]);
  }

  function updateTrainTiming(t) {
    const el = $("trainTiming");
    if (!el) return;
    const finished = ["completed", "failed", "stopped"].includes(t.status);
    const waiting = ["pending", "queued"].includes(t.status);
    const elapsed = fmtDuration(t.elapsed_seconds);
    let eta = "计算中";
    if (finished) eta = "已结束";
    else if (waiting) eta = "等待开始";
    else if (t.eta_seconds !== null && t.eta_seconds !== undefined) {
      eta = fmtDuration(t.eta_seconds);
    }
    el.innerHTML =
      `<span>${finished ? "总耗时" : "已运行"} <b>${elapsed}</b></span>` +
      `<span>${finished ? "状态" : "预计剩余"} <b>${eta}</b></span>`;
  }

  function updateTrainUI(t) {
    let label = statusLabel(t);
    const dataPct = (t.metrics || {}).data_progress;
    if (dataPct != null) label += ` · 数据准备 ${fmt(dataPct, 1)}%`;
    if (t.error) label += ` · ${t.error}`;
    $("trainStatus").textContent =
      `任务 ${t.name} · ${label} · 第 ${t.epoch || 0}/${t.total_epochs || 0} 轮` +
      (t.kind ? ` · ${t.kind}` : "");
    $("trainProgress").style.width = `${Math.max(0, Math.min(100, t.progress || 0))}%`;
    updateTrainTiming(t);
    $("btnStopTrain").disabled = !isActive(t);
    const m = t.metrics || {};
    const chips = [["设备/状态", statusLabel(t)]];
    if (t.epoch !== undefined) chips.push(["轮次", `${t.epoch || 0}/${t.total_epochs || 0}`]);
    const metricLabels = { data_progress: "数据准备" };
    Object.keys(m).forEach((k) => {
      const v = m[k];
      chips.push([metricLabels[k] || k,
        typeof v === "number" ? fmt(v, 4) : String(v)]);
    });
    $("trainMetrics").innerHTML = chips.map(([k, v]) =>
      `<div class="metric">${esc(k)}<b>${esc(v)}</b></div>`).join("");
    renderQueue();
    const hist = (t.live_history && t.live_history.length) ? t.live_history : (t.history || []);
    drawChart(hist);
    if (t.result && t.result.latest_url) {
      $("galleryLatest").src = t.result.latest_url + "?t=" + Date.now();
      $("galleryLatest").style.display = ""; $("galleryEmpty").style.display = "none";
    }
  }

  async function refreshTasks() {
    try {
      S.tasks = (await api("/api/gan/train/tasks")).tasks || [];
    } catch (e) { S.tasks = []; }
    renderTaskTable(); renderQueue(); fillVisTasks();
  }

  function renderTaskTable() {
    const body = $("taskHistoryBody");
    if (!S.tasks.length) {
      body.innerHTML = '<tr><td colspan="7" class="empty">暂无任务</td></tr>';
      return;
    }
    body.innerHTML = S.tasks.slice(0, 60).map((t) => {
      const m = t.metrics || {};
      const keys = Object.keys(m).filter((k) => typeof m[k] === "number").slice(0, 3);
      const summary = keys.length ? keys.map((k) => `${k} ${fmt(m[k], 3)}`).join(" / ")
        : (t.best && Object.keys(t.best).length ? JSON.stringify(t.best) : "-");
      const active = isActive(t);
      return `<tr>
        <td title="${esc(t.save_dir)}">${esc(t.name)}</td>
        <td><span class="pill ${esc(t.kind)}">${esc(t.kind)}</span></td>
        <td><span class="pill ${esc(t.status)}">${esc(statusLabel(t))}</span></td>
        <td>${t.epoch || 0}/${t.total_epochs || 0}</td>
        <td>${esc(summary)}</td><td>${esc(t.created_at || "")}</td>
        <td class="row">
          <button class="btn small" data-view="${esc(t.id)}">查看</button>
          ${active ? `<button class="btn small danger" data-stop="${esc(t.id)}">停止</button>` : ""}
          ${!active && t.kind === "gan_train" && t.resumable
            ? `<button class="btn small" data-resume="${esc(t.id)}">继续训练</button>` : ""}
          ${!active ? `<button class="btn small danger" data-del="${esc(t.id)}">删除</button>` : ""}
          ${t.kind === "gan_train" ? `<a class="btn small" href="/api/gan/train/tasks/${encodeURIComponent(t.id)}/download?kind=gen_best">最优权重</a>` : ""}
        </td></tr>`;
    }).join("");
    body.querySelectorAll("[data-view]").forEach((b) =>
      b.addEventListener("click", () => viewTask(b.dataset.view)));
    body.querySelectorAll("[data-resume]").forEach((b) =>
      b.addEventListener("click", () => resumeTask(b.dataset.resume)));
    body.querySelectorAll("[data-stop]").forEach((b) =>
      b.addEventListener("click", async () => {
        try { await api(`/api/gan/train/tasks/${b.dataset.stop}/stop`, { method: "POST" }); toast("已发送停止请求"); }
        catch (e) { toast(e.message, true); }
      }));
    body.querySelectorAll("[data-del]").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!confirm("删除该任务记录？（训练产物默认保留）")) return;
        try {
          await api(`/api/gan/train/tasks/${b.dataset.del}`, { method: "DELETE" });
          toast("任务记录已删除"); await refreshTasks();
        } catch (e) { toast(e.message, true); }
      }));
  }

  async function resumeTask(id) {
    const body = { task_id: id };
    const bs = prompt("续训 Batch Size（留空沿用原配置；显存不足可填更小值）", "");
    if (bs !== null && bs.trim() !== "") {
      const n = Number(bs);
      if (Number.isFinite(n) && n > 0) body.batch_size = Math.floor(n);
    }
    try {
      const r = await api("/api/gan/train/resume", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.model) selectCategoryForModel(r.model);
      openCv(); setMode("train");
      await refreshTasks();
      if (Number(r.queue_position) > 0) {
        // 续训任务排队时同样不覆盖正在训练任务的实时可视化
        await keepRunningVisible();
        toast(`已加入训练队列（第 ${r.queue_position} 位）：${r.name}`);
      } else {
        toast(`已继续训练：${r.name}（从 ${r.resume_from.split(/[\\\\/]/).pop()}）`);
        await viewTask(r.task_id);
      }
    } catch (e) {
      toast("续训失败: " + e.message, true);
    }
  }

  async function viewTask(id) {
    try {
      const t = await api(`/api/gan/train/tasks/${id}`);
      if (t.kind === "data_preprocess") {
        document.querySelector('#mainNav .nav-btn[data-panel="preprocess"]').click();
        $("prepStatus").textContent = `${t.name} · ${statusLabel(t)}`;
        $("prepLog").textContent = (await api(`/api/gan/train/tasks/${id}/log?tail=200`)).log || "";
        return;
      }
      const cfg = (t.result && t.result.config) || {};
      const model = cfg.name || cfg.model || t.result && t.result.model;
      if (model) selectCategoryForModel(model);
      openCv();
      if (t.kind === "gan_test") {
        setMode("test");
        showTestTask(t);
        return;
      }
      setMode("train");
      S.currentTaskId = id; S.lastEpoch = -1;
      updateTrainUI(t);
      const log = await api(`/api/gan/train/tasks/${id}/log?tail=200`);
      $("trainLog").textContent = log.log || "（暂无日志）";
      await loadGallery(id);
      if (isActive(t)) startTrainPolling(id); else stopTrainPolling();
    } catch (e) { toast(e.message, true); }
  }

  async function loadGallery(id) {
    if (!id) return;
    try {
      const g = await api(`/api/gan/gallery/${id}`);
      if (g.latest_url) {
        $("galleryLatest").src = g.latest_url + "?t=" + Date.now();
        $("galleryLatest").style.display = ""; $("galleryEmpty").style.display = "none";
      } else {
        $("galleryLatest").style.display = "none"; $("galleryEmpty").style.display = "";
      }
      $("galleryInfo").textContent = `${g.name} · ${g.samples.length} 个采样点`;
      $("galleryStrip").innerHTML = g.samples.slice(-14).reverse().map((s) =>
        `<img src="${s.url}?t=${Date.now()}" title="${esc(s.name)}" data-full="${s.url}">`).join("");
      $("galleryStrip").querySelectorAll("img").forEach((img) =>
        img.addEventListener("click", () => {
          $("galleryLatest").src = img.dataset.full + "?t=" + Date.now();
          $("galleryLatest").style.display = "";
        }));
    } catch (e) { /* not ready */ }
  }

  // ---------------------------------------------------------------- chart
  function drawChart(points) {
    const canvas = $("lossChart");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 900, h = canvas.clientHeight || 260;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 50, r: 14, t: 22, b: 24 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    ctx.font = "11px Segoe UI, sans-serif";
    const theme = document.documentElement.getAttribute("data-theme") || "light";
    const dark = theme === "dark" || theme === "navy";
    const cs = getComputedStyle(document.documentElement);
    const brand = cs.getPropertyValue("--brand").trim() || "#4f46e5";
    const textColor = dark ? "#94a3b8" : "#9aa3b8";
    const gridColor = dark ? "#263248" : "#e8ecf5";
    const green = dark ? "#34d399" : "#0f9d58";
    const orange = dark ? "#fbbf24" : "#d97706";
    const red = dark ? "#f87171" : "#dc2626";
    const violet = dark ? "#c4b5fd" : "#7c3aed";
    if (!points || !points.length) {
      ctx.fillStyle = textColor; ctx.textAlign = "center";
      ctx.fillText("暂无曲线数据（训练开始后实时绘制）", w / 2, h / 2); return;
    }
    const isLive = points[0].step != null;
    const xs = points.map((p) => isLive ? p.step : p.epoch);
    const seriesDefs = [
      ["d_loss", "D loss", brand], ["g_loss", "G loss", green],
      ["rec_loss", "Recon", orange], ["content_loss", "Content", red],
      ["cycle_loss", "Cycle", violet],
    ];
    const series = seriesDefs.map(([k, label, color]) => ({
      key: k, label, color,
      ys: points.map((p) => (p[k] == null ? null : Number(p[k]))),
    })).filter((s) => s.ys.some((v) => v != null && Number.isFinite(v)));
    const vals = []; series.forEach((s) => s.ys.forEach((v) => { if (v != null && Number.isFinite(v)) vals.push(v); }));
    if (!vals.length) return;
    let minY = Math.min(...vals), maxY = Math.max(...vals);
    if (maxY - minY < 1e-6) { maxY += 0.5; minY -= 0.5; }
    const py = (maxY - minY) * 0.1; minY -= py; maxY += py;
    const minX = xs[0], maxX = xs[xs.length - 1] || 1;
    const sx = (x) => pad.l + (maxX === minX ? pw / 2 : (x - minX) / (maxX - minX) * pw);
    const sy = (y) => pad.t + (1 - (y - minY) / (maxY - minY)) * ph;
    ctx.strokeStyle = gridColor; ctx.fillStyle = textColor; ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ph * i / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillText((maxY - (maxY - minY) * i / 4).toFixed(3), pad.l - 6, y + 3.5);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      ctx.fillText(String(Math.round(minX + (maxX - minX) * i / 4)),
        pad.l + pw * i / 4, h - 8);
    }
    series.forEach((s) => {
      ctx.beginPath(); ctx.lineWidth = 1.9; ctx.strokeStyle = s.color;
      let started = false;
      s.ys.forEach((y, i) => {
        if (y == null || !Number.isFinite(y)) return;
        const px = sx(xs[i]), pyy = sy(y);
        if (!started) { ctx.moveTo(px, pyy); started = true; } else ctx.lineTo(px, pyy);
      });
      ctx.stroke();
    });
    ctx.textAlign = "left";
    let lx = pad.l;
    series.forEach((s) => {
      ctx.fillStyle = s.color; ctx.fillRect(lx, 6, 14, 3);
      ctx.fillStyle = textColor; ctx.fillText(s.label, lx + 20, 10);
      lx += 74;
    });
  }

  // ---------------------------------------------------------------- infer
  function collectGenerate() {
    const weight = $("inferWeightSelect").value;
    if (!weight) throw new Error("请选择生成器权重");
    const seed = $("inferSeed").value;
    const source = $("inferSourceMode").value;
    const folder = source === "folder"
      ? (text("inferFolderPath") || $("inferFolderSelect").value) : null;
    if (source === "folder" && !folder) {
      throw new Error("请选择已上传数据集或填写服务器文件夹");
    }
    return {
      weight_path: weight, mode: $("inferMode").value, n: num("inferN", 16),
      seed: seed === "" ? null : Number(seed), device: $("inferDeviceSelect").value,
      grid_cols: num("inferCols", 4), truncation: num("inferTrunc", 1),
      labels: text("inferLabels") || null, which: $("inferWhich").value,
      image_b64: source === "single" ? S.inferB64 : null,
      text: text("inferText") || null,
      folder_path: folder, max_files: 5,
      save: $("inferSave").checked,
      output_dir: text("inferSaveDir") || null,
      model: $("inferAlgorithmSelect").value || null,
      latent_dim: 0, img_size: 0, channels: 0,
    };
  }

  async function runGenerate() {
    let body;
    try { body = collectGenerate(); } catch (e) { toast(e.message, true); return; }
    $("inferStatus").textContent = "推理中…"; $("btnGenerate").disabled = true;
    $("btnDownloadInfer").disabled = true;
    $("inferSaveHint").textContent = "";
    $("inferBatchGrid").style.display = "none";
    try {
      const r = await api("/api/gan/generate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      $("inferEmpty").style.display = "none";
      if (r.mode === "folder") {
        const items = (r.results || []).slice(0, 5);
        $("inferGrid").style.display = "none";
        $("inferStrip").innerHTML = "";
        $("inferBatchGrid").style.display = "";
        $("inferBatchGrid").innerHTML = items.map((it) => `
          <figure><img src="${it.output_b64}" alt="${esc(it.name)}">
          <figcaption>${esc(it.name)}</figcaption></figure>`).join("")
          || '<div class="empty">没有可显示的推理结果</div>';
        S.inferResult = {
          kind: "folder",
          items: items.map((it) => ({
            name: it.name, b64: it.output_b64,
          })),
        };
        const c = r.config || {};
        $("inferConfig").textContent =
          `文件夹推理 · ${c.name}（${c.family}） · 展示 ${items.length}/${r.count} 张` +
          ` · 分辨率 ${c.img_size}×${c.img_size}`;
        $("inferStatus").textContent = `完成：${r.count} 张（最多展示前 5 张）` +
          ((r.errors || []).length ? `，跳过 ${r.errors.length} 张` : "");
      } else {
        $("inferGrid").src = r.grid_b64; $("inferGrid").style.display = "";
        $("inferBatchGrid").style.display = "none";
        $("inferBatchGrid").innerHTML = "";
        const c = r.config || {};
        $("inferConfig").textContent =
          `模式 ${r.mode} · 算法 ${c.name}（${c.family}） · 噪声 ${c.latent_dim}` +
          ` · 分辨率 ${c.img_size}×${c.img_size} · 通道 ${c.channels}` +
          (r.seed != null ? ` · 种子 ${r.seed}` : "") + ` · ${r.grid_url}`;
        $("inferStrip").innerHTML = (r.images || []).slice(0, 16).map((src) =>
          `<img src="${src}" alt="result">`).join("");
        S.inferResult = { kind: "single", grid: r.grid_b64 };
        $("inferStatus").textContent = `完成：${r.n} 张`;
      }
      $("inferSaveHint").textContent = r.saved_dir
        ? `已保存到 ${r.saved_dir}` : "";
      $("btnDownloadInfer").disabled = !(S.inferResult &&
        (S.inferResult.grid || (S.inferResult.items || []).length));
      toast("推理完成");
    } catch (e) {
      $("inferStatus").textContent = ""; toast("推理失败: " + e.message, true);
    } finally { $("btnGenerate").disabled = false; }
  }

  function updateInferSourceFields() {
    const folder = $("inferSourceMode").value === "folder";
    $("inferSingleField").style.display = folder ? "none" : "";
    $("inferFolderFields").style.display = folder ? "" : "none";
    $("inferFolderPath").disabled = !folder;
    $("inferFolderSelect").disabled = !folder;
    $("inferSaveDir").disabled = !$("inferSave").checked;
  }

  async function downloadInferResult() {
    const res = S.inferResult;
    if (!res) return;
    try {
      if (res.kind === "folder") {
        await downloadZip(res.items, `inference_${Date.now()}.zip`);
      } else {
        downloadDataUrl(res.grid, `inference_${Date.now()}.png`);
      }
    } catch (e) { toast(e.message, true); }
  }

  async function runLatentWalk() {
    const weight = $("walkWeightSelect").value;
    if (!weight) { toast("请选择生成器权重", true); return; }
    $("walkStatus").textContent = "生成中…";
    try {
      const r = await api("/api/gan/latent_walk", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          weight_path: weight, steps: num("walkSteps", 8),
          mode: $("walkMode").value, device: $("inferDeviceSelect").value,
          seed: text("walkSeed") === "" ? null : Number(text("walkSeed")),
        }),
      });
      $("walkGrid").src = r.grid_b64; $("walkGrid").style.display = "";
      $("walkStatus").textContent = `完成 · ${r.grid_url}`;
    } catch (e) { $("walkStatus").textContent = ""; toast(e.message, true); }
  }

  function renderDiffFrames(frames) {
    const box = $("diffFrames");
    box.innerHTML = (frames || []).map((src, i) => `
      <figure><img src="${src}" alt="diffusion step ${i}">
      <figcaption>${i + 1}</figcaption></figure>`).join("")
      || '<div class="empty">暂无过程帧</div>';
  }

  async function runDiffForward() {
    if (!S.inferB64) { toast("请先在推理页上传输入图片", true); return; }
    $("diffStatus").textContent = "加噪中…";
    try {
      const r = await api("/api/gan/diffusion/forward", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_b64: S.inferB64, steps: num("diffSteps", 12),
          T: num("diffT", 1000), schedule: $("diffSchedule").value,
          channels: 3, img_size: 64,
          seed: text("diffSeed") === "" ? null : Number(text("diffSeed")),
        }),
      });
      renderDiffFrames(r.frames);
      $("diffStatus").textContent = `加噪完成 · ${r.steps} 帧`;
    } catch (e) { $("diffStatus").textContent = ""; toast(e.message, true); }
  }

  async function runDiffDenoise() {
    const weight = $("inferWeightSelect").value;
    if (!weight) { toast("请选择 Diffusion 生成器权重", true); return; }
    $("diffStatus").textContent = "去噪中…";
    try {
      const r = await api("/api/gan/diffusion/denoise", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          weight_path: weight, steps: num("diffSteps", 12),
          seed: text("diffSeed") === "" ? null : Number(text("diffSeed")),
          device: $("inferDeviceSelect").value,
          model: $("inferAlgorithmSelect").value || null,
          text: text("inferText") || null,
          image_b64: S.inferB64 || null, n: 1,
        }),
      });
      const frames = (r.frames || []).slice();
      if (r.final_b64) frames.push(r.final_b64);
      renderDiffFrames(frames);
      $("diffStatus").textContent = `去噪完成 · ${r.steps} 步`;
    } catch (e) { $("diffStatus").textContent = ""; toast(e.message, true); }
  }

  // ---------------------------------------------------------------- onnx
  async function refreshOnnx() {
    try {
      S.onnx = (await api("/api/gan/onnx/models")).models || [];
    } catch (e) { S.onnx = []; }
    renderOnnxTable();
  }

  function renderOnnxTable() {
    const body = $("onnxTableBody");
    if (!S.onnx.length) {
      body.innerHTML = '<tr><td colspan="6" class="empty">暂无 ONNX 模型</td></tr>';
      return;
    }
    body.innerHTML = S.onnx.map((m, i) => `<tr>
      <td>${esc(m.name)}</td><td>${esc(m.model)}</td><td>${esc(m.kind)}</td>
      <td>${m.size_mb} MB</td>
      <td>${m.verify && m.verify.ok ? '<span class="pill completed">通过</span>'
        : '<span class="pill stopped">未校验</span>'}</td>
      <td class="row">
        <button class="btn small" data-onnx="${i}">选择</button>
        <a class="btn small" href="${esc(m.url)}" download>下载</a>
      </td></tr>`).join("");
    body.querySelectorAll("[data-onnx]").forEach((b) => b.addEventListener("click", () => {
      const m = S.onnx[Number(b.dataset.onnx)];
      S.selectedOnnx = m.path; toast(`已选择 ${m.name}`);
    }));
  }

  async function exportOnnx() {
    const weight = $("deployWeightSelect").value;
    if (!weight) { toast("请选择生成器权重", true); return; }
    $("onnxStatus").textContent = "导出中…"; $("btnExportOnnx").disabled = true;
    try {
      const r = await api("/api/gan/onnx/export", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          weight_path: weight,
          model: $("deployAlgorithmSelect").value || null,
          which: $("deployWhich").value,
          run_name: text("deployRunName") || null,
          opset: num("deployOpset", 13), dynamic_batch: $("deployDynamic").checked,
          steps: num("deploySteps", 0), verify: $("deployVerify").checked,
        }),
      });
      $("onnxStatus").textContent =
        `导出成功 · ${r.size_mb} MB · 校验：${r.verify.ok ? "通过" : r.verify.message}`;
      $("onnxSnippet").textContent = r.snippet || "";
      S.selectedOnnx = r.path;
      await refreshOnnx(); toast("ONNX 导出完成");
    } catch (e) {
      $("onnxStatus").textContent = ""; toast("导出失败: " + e.message, true);
    } finally { $("btnExportOnnx").disabled = false; }
  }

  async function runOnnxInfer() {
    if (!S.selectedOnnx) { toast("请先在已导出模型中选择一个", true); return; }
    $("onnxInferStatus").textContent = "运行中…";
    try {
      const r = await api("/api/gan/onnx/infer", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          onnx_path: S.selectedOnnx, n: num("onnxInferN", 4),
          seed: 42, image_b64: S.onnxB64, device: "cpu",
          text: text("onnxInferText") || null,
        }),
      });
      $("onnxInferGrid").src = r.grid_b64; $("onnxInferGrid").style.display = "";
      $("onnxInferStatus").textContent = `输出形状 ${JSON.stringify(r.shape)}`;
    } catch (e) { $("onnxInferStatus").textContent = ""; toast(e.message, true); }
  }

  // ---------------------------------------------------------------- test
  async function startTest() {
    const weight = $("testWeightSelect").value;
    if (!weight) { toast("请选择生成器权重", true); return; }
    const metrics = [];
    if ($("metricPsnr").checked) metrics.push("psnr");
    if ($("metricSsim").checked) metrics.push("ssim");
    if ($("metricMse").checked) metrics.push("mse");
    const body = {
      weight_path: weight,
      model: $("testAlgorithmSelect").value || null,
      dataset: $("testDatasetSelect").value,
      dataset_path: text("testDatasetPath") || null,
      dataset_path_b: text("testDatasetPathB") || null,
      n: num("testN", 64), batch_size: num("testBatch", 16),
      device: $("testDeviceSelect").value, seed: num("testSeed", 42),
      metrics, compute_fid: $("testFid").checked,
      save: $("testSave").checked, output_dir: text("testSaveDir") || null,
      img_size: 0, channels: 0, scale: num("scale", 4),
    };
    if (["folder", "paired", "cycle", "sr", "text2img"].includes(body.dataset) && !body.dataset_path) {
      toast("该数据集类型需要目录", true); return;
    }
    try {
      const r = await api("/api/gan/test", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      S.testTaskId = r.task_id; $("btnStopTest").disabled = false;
      $("testStatus").textContent = `测试任务 ${r.name} 已创建`;
      $("testMetrics").innerHTML = ""; $("testPreviews").innerHTML = "";
      $("testLog").textContent = "测试日志…";
      pollTest(); S.testTimer = setInterval(pollTest, 1500);
      refreshTasks();
    } catch (e) { toast("启动测试失败: " + e.message, true); }
  }

  async function pollTest() {
    if (!S.testTaskId) return;
    try {
      const t = await api(`/api/gan/train/tasks/${S.testTaskId}`);
      $("testStatus").textContent = `${t.name} · ${statusLabel(t)}`;
      $("testProgress").style.width = `${Math.max(0, Math.min(100, t.progress || 0))}%`;
      if (t.status === "running" || t.status === "failed" || t.status === "stopped") {
        const log = await api(`/api/gan/train/tasks/${S.testTaskId}/log?tail=120`);
        $("testLog").textContent = log.log || "";
      }
      if (!isActive(t)) {
        clearInterval(S.testTimer); S.testTimer = null; $("btnStopTest").disabled = true;
        showTestTask(t); refreshTasks();
      }
    } catch (e) { clearInterval(S.testTimer); S.testTimer = null; }
  }

  function showTestTask(t) {
    S.testTaskId = t.id; $("testStatus").textContent = `${t.name} · ${statusLabel(t)}`;
    setMode("test");
    const r0 = t.result || {};
    const model = (r0.config && (r0.config.name || r0.config.model)) || r0.model;
    if (model) selectCategoryForModel(model);
    if (r0.weight && [...$("testWeightSelect").options].some(
      (o) => o.value === r0.weight)) {
      $("testWeightSelect").value = r0.weight;
    }
    if (isActive(t) && !S.testTimer) {
      $("btnStopTest").disabled = false;
      S.testTimer = setInterval(pollTest, 1500);
    }
    const r = t.result || {};
    const m = r.metrics || {};
    $("testMetrics").innerHTML = Object.keys(m).length ? Object.keys(m).map((k) =>
      `<div class="metric">${esc(k)}<b>${esc(typeof m[k] === "number" ? fmt(m[k], 4) : m[k])}</b></div>`).join("") : "";
    $("testWarnings").textContent = (r.warnings || []).join("；");
    $("testSaveHint").textContent = r.saved_dir
      ? `已保存到 ${r.saved_dir}` : "";
    $("testPreviews").innerHTML = (r.previews || []).map((u) =>
      `<img src="${u}?t=${Date.now()}" style="height:120px;border-radius:8px;border:1px solid var(--line)">`).join("");
    if (r.warnings && r.warnings.length) $("testLog").textContent += "\n[WARN] " + r.warnings.join("\n");
  }

  // ---------------------------------------------------------------- data
  let treeSeq = 0;

  function treeSize(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }

  function renderTreeEntries(box, entries, depth) {
    box.innerHTML = "";
    if (!entries.length) {
      const empty = document.createElement("div");
      empty.className = "ds-empty";
      empty.style.paddingLeft = `${24 + depth * 18}px`;
      empty.textContent = "空目录";
      box.appendChild(empty);
      return;
    }
    entries.forEach((e) => {
      const node = document.createElement("div");
      node.className = "ds-node";
      const row = document.createElement("div");
      row.className = "ds-row" + (e.type === "dir" ? " ds-dir" : " ds-file");
      row.dataset.path = e.path || "";
      row.dataset.type = e.type || "file";
      row.dataset.depth = String(depth);
      row.style.paddingLeft = `${6 + depth * 18}px`;
      const twisty = document.createElement("span");
      twisty.className = "ds-twisty";
      twisty.textContent = e.type === "dir" ? "▸" : "";
      const name = document.createElement("span");
      name.className = "ds-name";
      name.textContent = e.name || "";
      const meta = document.createElement("span");
      meta.className = "ds-meta";
      meta.textContent = e.type === "dir" ? "目录" : treeSize(e.size);
      row.append(twisty, name, meta);
      node.appendChild(row);
      if (e.type === "dir") {
        const children = document.createElement("div");
        children.className = "ds-children";
        children.hidden = true;
        node.appendChild(children);
        row.addEventListener("click", () => toggleTreeNode(row));
      }
      box.appendChild(node);
    });
  }

  async function toggleTreeNode(row) {
    const node = row.parentElement;
    if (!node) return;
    const children = Array.from(node.children).find(
      (c) => c.classList && c.classList.contains("ds-children"));
    if (!children) return;
    const twisty = row.querySelector(".ds-twisty");
    if (!children.dataset.loaded) {
      children.dataset.loaded = "1";
      row.classList.add("loading");
      try {
        const ds = $("treeDatasetSelect").value;
        const depth = parseInt(row.dataset.depth || "0", 10) || 0;
        const r = await api(`/api/data/tree?path=${encodeURIComponent(ds)}` +
          `&rel=${encodeURIComponent(row.dataset.path || "")}`);
        renderTreeEntries(children, r.entries || [], depth + 1);
        children.hidden = false;
        if (twisty) twisty.textContent = "▾";
      } catch (e) {
        children.dataset.loaded = "";
        toast(e.message, true);
      } finally {
        row.classList.remove("loading");
      }
      return;
    }
    children.hidden = !children.hidden;
    if (twisty) twisty.textContent = children.hidden ? "▸" : "▾";
  }

  async function browseTree() {
    const ds = $("treeDatasetSelect").value;
    const box = $("treeView");
    if (!box) return;
    const token = ++treeSeq;
    if (!ds) {
      box.innerHTML = '<div class="ds-tree-empty">选择数据集后点击目录逐级查看</div>';
      return;
    }
    box.innerHTML = '<div class="ds-tree-empty">加载中…</div>';
    try {
      const r = await api(`/api/data/tree?path=${encodeURIComponent(ds)}&rel=`);
      if (token !== treeSeq) return;
      box.innerHTML = "";
      const root = document.createElement("div");
      root.className = "ds-root";
      root.textContent = r.name || ds;
      box.appendChild(root);
      const wrap = document.createElement("div");
      renderTreeEntries(wrap, r.entries || [], 0);
      box.appendChild(wrap);
    } catch (e) {
      if (token !== treeSeq) return;
      box.innerHTML = `<div class="ds-tree-empty">${esc(e.message)}</div>`;
      toast(e.message, true);
    }
  }

  async function runPreprocess() {
    const source = text("prepSourcePath") || $("prepSourceSelect").value;
    if (!source) { toast("请选择源数据集或填写路径", true); return; }
    $("prepStatus").textContent = "提交中…";
    try {
      const r = await api("/api/data/preprocess", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source, name: text("prepName") || "preprocessed",
          resize: num("prepResize", 0), grayscale: $("prepGray").checked,
          format: $("prepFormat").value || "",
          split_paired: $("prepSplitPaired").checked,
          make_sr: $("prepMakeSr").checked, sr_scale: num("prepSrScale", 4),
          split_val: num("prepSplitVal", 0),
        }),
      });
      S.prepTaskId = r.task_id;
      $("prepStatus").textContent = `任务 ${r.name} 已创建`;
      pollPrep(); S.prepTimer = setInterval(pollPrep, 1500);
    } catch (e) { $("prepStatus").textContent = ""; toast(e.message, true); }
  }

  async function pollPrep() {
    if (!S.prepTaskId) return;
    try {
      const t = await api(`/api/gan/train/tasks/${S.prepTaskId}`);
      $("prepStatus").textContent = `${t.name} · ${statusLabel(t)}`;
      const log = await api(`/api/gan/train/tasks/${S.prepTaskId}/log?tail=80`);
      $("prepLog").textContent = log.log || "";
      if (!isActive(t)) {
        clearInterval(S.prepTimer); S.prepTimer = null;
        if (t.result && t.result.counts) {
          $("prepStatus").textContent = `${t.name} · 完成 · ${JSON.stringify(t.result.counts)}`;
        }
        refreshPrepTasks(); refreshUploads();
      }
    } catch (e) { clearInterval(S.prepTimer); S.prepTimer = null; }
  }

  async function refreshPrepTasks() {
    try {
      const tasks = (await api("/api/data/preprocess/tasks")).tasks || [];
      $("prepTaskBody").innerHTML = tasks.length ? tasks.slice(0, 20).map((t) =>
        `<tr><td>${esc(t.name)}</td><td><span class="pill ${esc(t.status)}">${esc(statusLabel(t))}</span></td>
         <td>${esc(t.result && t.result.counts ? JSON.stringify(t.result.counts) : "-")}</td></tr>`).join("")
        : '<tr><td colspan="3" class="empty">暂无预处理任务</td></tr>';
    } catch (e) { /* ignore */ }
  }

  // ---------------------------------------------------------------- visualize
  function updateVisSourceFields() {
    const single = $("visSourceMode").value === "single";
    $("visSingleField").style.display = single ? "" : "none";
    $("visFolderFields").style.display = single ? "none" : "";
    $("visSaveDir").disabled = !$("visSave").checked;
  }

  async function loadVisGallery() {
    const mode = $("visSourceMode").value;
    let path = "";
    if (mode === "single") {
      if (!S.visB64) { toast("请选择单张图像", true); return; }
    } else {
      path = text("visPath") || $("visDatasetSelect").value ||
        $("treeDatasetSelect").value;
      if (!path) { toast("请选择数据集或填写服务器路径", true); return; }
    }
    const btn = $("btnLoadGallery");
    btn.disabled = true;
    $("btnDownloadVis").disabled = true;
    $("visSaveHint").textContent = "";
    try {
      const r = await api("/api/data/visualize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode, path, image_b64: mode === "single" ? S.visB64 : null,
          n: mode === "single" ? 1 : Math.min(5, num("visN", 5)),
          save: $("visSave").checked,
          output_dir: text("visSaveDir") || null,
        }),
      });
      const images = (r.images || []).slice(0, 5);
      $("visGallery").innerHTML = images.map((im) =>
        `<figure><img src="${im.b64}" alt="${esc(im.name)}"><figcaption>${esc(im.path || im.name)}</figcaption></figure>`).join("")
        || '<div class="empty">没有图片</div>';
      S.visResult = { mode: r.mode, images };
      $("btnDownloadVis").disabled = !images.length;
      $("visSaveHint").textContent = r.saved_dir
        ? `已保存到 ${r.saved_dir}` : "";
      toast(`可视化完成：${images.length} 张`);
    } catch (e) { toast(e.message, true); }
    finally { btn.disabled = false; }
  }

  async function downloadVisResult() {
    const res = S.visResult;
    if (!res || !(res.images || []).length) return;
    try {
      if (res.mode === "folder") {
        await downloadZip(res.images.map((im) => ({
          name: im.name, b64: im.b64,
        })), `visualization_${Date.now()}.zip`);
      } else {
        downloadDataUrl(res.images[0].b64,
          `visualization_${Date.now()}.png`);
      }
    } catch (e) { toast(e.message, true); }
  }

  function fillVisTasks() {
    const sel = $("visTaskSelect");
    if (!sel) return;
    fillSelect(sel, [{ value: "", label: "— 选择训练任务 —" }].concat(
      S.tasks.filter((t) => t.kind === "gan_train").map((t) => ({
        value: t.id, label: `${t.name}（${statusLabel(t)}）` }))));
  }

  async function loadTaskGallery() {
    const id = $("visTaskSelect").value;
    if (!id) { toast("请选择训练任务", true); return; }
    try {
      const g = await api(`/api/gan/gallery/${id}`);
      if (g.latest_url) {
        $("visTaskGrid").src = g.latest_url + "?t=" + Date.now();
        $("visTaskGrid").style.display = "";
      }
      $("visTaskStrip").innerHTML = g.samples.map((s) =>
        `<img src="${s.url}?t=${Date.now()}" title="${esc(s.name)}">`).join("");
    } catch (e) { toast(e.message, true); }
  }

  // ---------------------------------------------------------------- system
  async function loadSystem() {
    try {
      const st = await api("/api/system/status");
      $("sysInfo").innerHTML = [
        ["平台", st.platform], ["Python", st.python],
        ["PyTorch", st.torch_version], ["CUDA", st.cuda_version || "-"],
        ["CUDA 可用", st.cuda_available ? "是" : "否"],
        ["项目目录", st.project_dir], ["运行时长", st.uptime_sec + " s"],
      ].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("");
      $("sysResource").innerHTML = [
        ["CPU", st.cpu_percent != null ? st.cpu_percent + " %" : "-"],
        ["CPU 核心", `${st.cpu_count || "-"}（物理 ${st.cpu_physical || "-"}）`],
        ["内存", st.memory_total_gb ? `${st.memory_used_gb} / ${st.memory_total_gb} GB（${st.memory_percent}%）` : "-"],
        ["磁盘", st.disk_total_gb ? `${st.disk_used_gb} / ${st.disk_total_gb} GB（${st.disk_percent}%）` : "-"],
        ["进程内存", st.process_rss_mb ? st.process_rss_mb + " MB" : "-"],
        ["GPU", (st.gpus || []).map((g) => esc(
          `${g.index}: ${g.name} ${g.used_gb || "-"}/${g.total_gb} GB`)
        ).join("<br>") || "无"],
      ].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><span>${v}</span></div>`).join("");
    } catch (e) { toast(e.message, true); }
    loadSystemLogs();
  }

  async function loadSystemLogs() {
    try {
      const r = await api("/api/system/logs?tail=400");
      const box = $("sysLog");
      const down = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
      box.textContent = (r.logs || []).map((l) => `[${l.ts}] ${l.text}`).join("\n") || "（暂无日志）";
      if (down) box.scrollTop = box.scrollHeight;
    } catch (e) { /* ignore */ }
  }

  // ---------------------------------------------------------------- proxy
  async function loadProxy() {
    try {
      const r = await api("/api/system/proxy");
      const c = r.config || {};
      $("proxyEnabled").checked = !!c.enabled;
      $("proxyHttp").value = c.http || "";
      $("proxyHttps").value = c.https || "";
      $("proxyNo").value = c.no_proxy || "127.0.0.1,localhost";
    } catch (e) { /* ignore */ }
  }

  function proxyConfig() {
    return {
      enabled: $("proxyEnabled").checked, http: text("proxyHttp"),
      https: text("proxyHttps"), no_proxy: text("proxyNo"),
    };
  }

  // ---------------------------------------------------------------- metrics/learning
  /* 评价指标可视化：公式 + 交互图 + 数值读数（纯前端 SVG，无外部依赖） */
  let _mvBuilt = false;

  function mvRand(seed) {
    let a = seed >>> 0;
    return () => {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function mvFrac(a, b) {
    return `<span class="mv-frac"><span class="num">${a}</span>` +
      `<span class="den">${b}</span></span>`;
  }
  function mvSqrt(x) {
    return `<span class="mv-sqrt">√<span class="mvsq">${x}</span></span>`;
  }
  function mvSvg(w, h, inner) {
    return `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg"` +
      ` font-family="Segoe UI, Microsoft YaHei, sans-serif">${inner}</svg>`;
  }
  const mvLn = (x1, y1, x2, y2, s, wd, dash) =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${s}"` +
    ` stroke-width="${wd || 1}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
  const mvTxt = (x, y, s, fill, size, anchor) =>
    `<text x="${x}" y="${y}" fill="${fill || "#66708a"}"` +
    ` font-size="${size || 11}"${anchor ? ` text-anchor="${anchor}"` : ""}>${s}</text>`;
  const mvRect = (x, y, w, h, fill, stroke, sw, op, dash) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"` +
    (stroke ? ` stroke="${stroke}" stroke-width="${sw || 1.2}"` +
      (dash ? ` stroke-dasharray="${dash}"` : "") : "") +
    (op !== undefined ? ` fill-opacity="${op}"` : "") + "/>";
  const mvPoly = (pts, stroke, fill, wd, op) =>
    `<polyline points="${pts}" fill="${fill || "none"}" stroke="${stroke}"` +
    ` stroke-width="${wd || 2}"${op !== undefined ? ` fill-opacity="${op}"` : ""}/>`;
  const mvClamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const mvGray = (v) => {
    const g = Math.round(mvClamp(v, 0, 255));
    return `rgb(${g},${g},${g})`;
  };
  const mvHeat = (a) => `rgba(220,38,38,${mvClamp(a, 0, 0.9).toFixed(3)})`;
  function mvSlider(id, min, max, step, val, label) {
    return `<div class="mv-ctl"><label>${label} <b id="${id}Val"></b></label>` +
      `<input type="range" id="${id}" min="${min}" max="${max}"` +
      ` step="${step}" value="${val}"></div>`;
  }
  function mvStat(label, val) {
    return `<span class="mv-stat">${label} <b>${val}</b></span>`;
  }
  function mvBindSlider(ctrl, id, draw, format) {
    const el = ctrl.querySelector("#" + id);
    const out = ctrl.querySelector("#" + id + "Val");
    const sync = () => {
      const v = parseFloat(el.value);
      out.textContent = format ? format(v) : v;
      draw(v);
    };
    el.addEventListener("input", sync);
    sync();
  }

  /* ---- PSNR ---- */
  const MV_PSNR = {
    id: "psnr", tag: "测试指标 · 重构/翻译/超分",
    name: "PSNR（峰值信噪比）",
    formula: `PSNR = 10·log<sub>10</sub>( ${mvFrac("MAX<sup>2</sup>", "MSE")} )` +
      `　，　MSE = ${mvFrac("1", "N")}Σ(x<sub>i</sub> − x̂<sub>i</sub>)<sup>2</sup>`,
    intro: "衡量输出与目标的像素级误差，单位 dB，越高越好。对亮度/对比度偏差敏感，" +
      "与人眼感知不完全一致，建议与 SSIM 配对使用；适用于 AE/VAE 重构、pix2pix、" +
      "CycleGAN 循环重建与 SRGAN 超分。",
    build(canvas, ctrl, read) {
      const draw = (eps) => {
        const rr = mvRand(11);
        const base = Array.from({ length: 36 }, () => 30 + rr() * 190);
        const noisy = base.map((v) => mvClamp(v + (rr() - 0.5) * eps * 2, 0, 255));
        const mse = eps * eps;
        const psnr = mse > 0 ? 10 * Math.log10(65025 / mse) : 100;
        const W = 390, H = 268, cell = 21;
        let s = mvTxt(84, 16, "参考 / 目标", "#172033", 11) +
          mvTxt(256, 16, "重建 / 翻译结果", "#172033", 11);
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            const i = r * 6 + c;
            s += mvRect(84 + c * cell, 26 + r * cell, cell - 2, cell - 2,
              mvGray(base[i]));
            s += mvRect(256 + c * cell, 26 + r * cell, cell - 2, cell - 2,
              mvGray(noisy[i]));
          }
        }
        const x0 = 34, y0 = 176, cw = 326, ch = 70;
        s += mvTxt(x0, 164, "PSNR 随像素误差 ε 的变化", "#172033", 11);
        s += mvLn(x0, y0 + ch, x0 + cw, y0 + ch, "#d9dfeb");
        s += mvLn(x0, y0, x0, y0 + ch, "#d9dfeb");
        const pts = [];
        for (let e = 1; e <= 80; e += 2) {
          const p = mvClamp(10 * Math.log10(65025 / (e * e)), 0, 60);
          pts.push(`${x0 + e / 80 * cw},${y0 + ch - p / 60 * ch}`);
        }
        s += mvPoly(pts.join(" "), "#4f46e5", null, 2.2);
        s += mvTxt(x0 + cw, y0 + ch + 14, "ε", "#66708a", 10, "end");
        s += mvTxt(x0 - 4, y0 + 8, "60dB", "#66708a", 9, "end");
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("MSE", mse.toFixed(1)) +
          mvStat("PSNR", mse ? psnr.toFixed(2) + " dB" : "∞") +
          mvStat("方向", "越高越好") +
          mvStat("典型参考", ">30 dB 较好");
      };
      ctrl.innerHTML = mvSlider("mvPsnrEps", 0, 80, 1, 12,
        "像素误差 ε（0–255）");
      mvBindSlider(ctrl, "mvPsnrEps", draw, (v) => v.toFixed(0));
    },
  };

  /* ---- SSIM ---- */
  const MV_SSIM = {
    id: "ssim", tag: "测试指标 · 结构保持",
    name: "SSIM（结构相似度）",
    formula: `SSIM = ${mvFrac("(2μ<sub>x</sub>μ<sub>y</sub>+C<sub>1</sub>)" +
      "(2σ<sub>xy</sub>+C<sub>2</sub>)",
      "(μ<sub>x</sub><sup>2</sup>+μ<sub>y</sub><sup>2</sup>+C<sub>1</sub>)" +
      "(σ<sub>x</sub><sup>2</sup>+σ<sub>y</sub><sup>2</sup>+C<sub>2</sub>)")}`,
    intro: "从亮度、对比度、结构三方面比较图像，范围通常 [0,1]，越接近 1 越好。" +
      "比 PSNR 更贴近人眼对结构和纹理的感知；适用于重构、翻译与超分的结构保持评估。",
    build(canvas, ctrl, read) {
      const draw = (dist) => {
        const rr = mvRand(23);
        const base = [];
        for (let y = 0; y < 12; y++) {
          for (let x = 0; x < 12; x++) {
            const dx = x - 5.5, dy = y - 5.5;
            let v = (dx * dx + dy * dy) < 15 ? 220 : 60;
            if (Math.abs(x - y) <= 1) v = 150;
            base.push(v);
          }
        }
        const shift = Math.round(dist / 18);
        const noisy = base.map((v, i) => {
          const sx = (i % 12 + shift) % 12;
          const sy = Math.floor(i / 12);
          const src = base[sy * 12 + sx];
          return mvClamp(src * (1 - dist / 260) + (rr() - 0.5) * dist, 0, 255);
        });
        const ssim = mvClamp(1 - dist / 115 - 0.02, 0, 1);
        const W = 470, H = 190, cell = 12;
        let s = mvTxt(40, 16, "参考结构", "#172033", 11) +
          mvTxt(196, 16, "失真结果", "#172033", 11) +
          mvTxt(306, 16, "差异图（误差越大越红）", "#172033", 10);
        for (let i = 0; i < 144; i++) {
          const x = i % 12, y = Math.floor(i / 12);
          s += mvRect(40 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvGray(base[i]));
          s += mvRect(196 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvGray(noisy[i]));
          const d = Math.abs(base[i] - noisy[i]) / 255;
          s += mvRect(306 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvHeat(d));
        }
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("SSIM", ssim.toFixed(3)) +
          mvStat("方向", "越接近 1 越好") +
          mvStat("范围", "0 – 1") +
          mvStat("观察", "结构/纹理是否保留");
      };
      ctrl.innerHTML = mvSlider("mvSsimDist", 0, 100, 1, 8, "失真程度");
      mvBindSlider(ctrl, "mvSsimDist", draw, (v) => v.toFixed(0) + "%");
    },
  };

  /* ---- MSE / MAE ---- */
  const MV_MSE = {
    id: "mse", tag: "测试指标 · 像素误差",
    name: "MSE / MAE（像素误差）",
    formula: `MSE = ${mvFrac("1", "N")}Σ(x<sub>i</sub>−x̂<sub>i</sub>)<sup>2</sup>` +
      `　，　MAE = ${mvFrac("1", "N")}Σ|x<sub>i</sub>−x̂<sub>i</sub>|`,
    intro: "最直接的逐像素误差，越低越好。MSE 对大误差更敏感（平方放大），MAE 更稳健。" +
      "训练中常用于 AE/VAE/AAE 重构损失、pix2pix L1、SRGAN 内容损失；" +
      "评价时通常作为 PSNR/SSIM 的补充。",
    build(canvas, ctrl, read) {
      const draw = (noise) => {
        const rr = mvRand(37);
        const W = 330, H = 232, cell = 15, ox = 42, oy = 26;
        let s = mvTxt(ox, 16, "逐像素绝对误差热力图", "#172033", 11);
        for (let i = 0; i < 144; i++) {
          const x = i % 12, y = Math.floor(i / 12);
          const a = (rr() * 0.45 + noise / 255) * (noise / 255 * 2.2 + 0.08);
          s += mvRect(ox + x * cell, oy + y * cell, cell - 1, cell - 1,
            mvHeat(a));
        }
        const mse = Math.pow(noise / 255, 2);
        const mae = noise / 255 * 0.78;
        s += mvTxt(ox, oy + 12 * cell + 18,
          "红色越深 = 单像素误差越大", "#66708a", 10);
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("MSE", mse.toFixed(4)) +
          mvStat("MAE", mae.toFixed(4)) +
          mvStat("方向", "越低越好") +
          mvStat("注意", "MSE 放大离群误差");
      };
      ctrl.innerHTML = mvSlider("mvMseNoise", 0, 80, 1, 14,
        "像素误差强度（0–255）");
      mvBindSlider(ctrl, "mvMseNoise", draw, (v) => v.toFixed(0));
    },
  };

  /* ---- FID ---- */
  const MV_FID = {
    id: "fid", tag: "测试指标 · 生成质量",
    name: "FID（Frechet Inception Distance）",
    formula: `FID = ||μ<sub>r</sub>−μ<sub>g</sub>||<sup>2</sup> + ` +
      `Tr(Σ<sub>r</sub>+Σ<sub>g</sub>−2(Σ<sub>r</sub>Σ<sub>g</sub>)<sup>1/2</sup>)`,
    intro: "用 Inception-V3 特征比较真实图像与生成图像的特征分布：均值差 + 协方差差。" +
      "越低越好，0 表示分布完全一致。适合评估无条件/条件生成的整体质量与多样性；" +
      "需要 Inception-V3 预训练权重（首次使用会联网下载）。",
    build(canvas, ctrl, read) {
      const gauss = (x, mu, sig) =>
        Math.exp(-((x - mu) ** 2) / (2 * sig * sig));
      const draw = (shift) => {
        const W = 390, H = 214, x0 = 34, y0 = 26, cw = 330, ch = 130;
        const muR = 0.4, muG = 0.4 + shift * 0.28;
        const sigR = 0.1, sigG = 0.1 + shift * 0.05;
        let s = mvTxt(x0, 16, "真实 / 生成特征的分布（示意）", "#172033", 11);
        s += mvLn(x0, y0 + ch, x0 + cw, y0 + ch, "#d9dfeb");
        const ptsR = [], ptsG = [];
        for (let i = 0; i <= 80; i++) {
          const x = i / 80;
          const px = x0 + x * cw;
          ptsR.push(`${px},${y0 + ch - gauss(x, muR, sigR) * ch * 0.9}`);
          ptsG.push(`${px},${y0 + ch - gauss(x, muG, sigG) * ch * 0.9}`);
        }
        s += mvPoly(ptsR.join(" "), "#2563eb", null, 2.2);
        s += mvPoly(ptsG.join(" "), "#d97706", null, 2.2);
        s += mvLn(x0 + muR * cw, y0 + 8, x0 + muR * cw, y0 + ch,
          "#2563eb", 1, "4 3");
        s += mvLn(x0 + muG * cw, y0 + 8, x0 + muG * cw, y0 + ch,
          "#d97706", 1, "4 3");
        s += mvTxt(x0 + cw, y0 + ch + 14, "特征空间", "#66708a", 10, "end");
        const fid = (shift * 2.4) ** 2 * 18 + shift * 12;
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("FID", fid.toFixed(1)) +
          mvStat("方向", "越低越好") +
          mvStat("理想值", "0（分布一致）") +
          mvStat("依赖", "Inception-V3");
      };
      ctrl.innerHTML = mvSlider("mvFidShift", 0, 1, 0.01, 0.15,
        "生成分布偏移程度");
      mvBindSlider(ctrl, "mvFidShift", draw, (v) => v.toFixed(2));
    },
  };

  /* ---- Inception Score ---- */
  const MV_IS = {
    id: "is", tag: "测试指标 · 生成质量",
    name: "Inception Score（IS）",
    formula: `IS = exp( E<sub>x</sub>[ KL( p(y|x) || p(y) ) ] )`,
    intro: "用 Inception-V3 分类概率衡量生成图像：单张图类别越确定（清晰）、" +
      "不同图像类别越分散（多样），分数越高。越高越好；需要 Inception-V3。" +
      "它对类别分布敏感，不能完全替代 FID，建议两者一起看。",
    build(canvas, ctrl, read) {
      const rr = mvRand(51);
      const classes = 5, samples = 4;
      const base = [];
      for (let s = 0; s < samples; s++) {
        const row = Array.from({ length: classes }, () => 0.1 + rr() * 0.8);
        const sum = row.reduce((a, b) => a + b, 0);
        base.push(row.map((v) => v / sum));
      }
      const draw = (collapse) => {
        const W = 390, H = 218, ox = 58, oy = 30, bw = 52, rh = 42;
        const probs = base.map((row) => {
          const mixed = row.map((v, i) =>
            (1 - collapse) * v + collapse * (i === 0 ? 1 : 0));
          const sum = mixed.reduce((a, b) => a + b, 0);
          return mixed.map((v) => v / sum);
        });
        let s = mvTxt(ox, 16, "每张生成图的类别概率 p(y|x)", "#172033", 11);
        for (let c = 0; c < classes; c++) {
          s += mvTxt(ox + c * bw + bw / 2, 26, "C" + c, "#66708a", 10, "middle");
        }
        probs.forEach((row, si) => {
          const y = oy + si * rh;
          s += mvTxt(ox - 8, y + 18, "图" + (si + 1), "#66708a", 10, "end");
          row.forEach((v, ci) => {
            const bh = v * 32;
            s += mvRect(ox + ci * bw + 8, y + 32 - bh, bw - 16, bh,
              `rgba(79,70,229,${0.3 + v * 0.7})`);
          });
        });
        const pbar = Array.from({ length: classes }, (_, ci) =>
          probs.reduce((a, row) => a + row[ci], 0) / samples);
        let kl = 0;
        probs.forEach((row) => {
          row.forEach((p, ci) => {
            kl += p * (Math.log(p + 1e-10) - Math.log(pbar[ci] + 1e-10));
          });
        });
        const is = Math.exp(kl / samples);
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("IS", is.toFixed(2)) +
          mvStat("方向", "越高越好") +
          mvStat("理想", "类别确定且多样") +
          mvStat("依赖", "Inception-V3");
      };
      ctrl.innerHTML = mvSlider("mvIsCollapse", 0, 1, 0.01, 0,
        "模式坍缩（0=多样，1=单一）");
      mvBindSlider(ctrl, "mvIsCollapse", draw, (v) => v.toFixed(2));
    },
  };

  /* ---- D / G 对抗损失 ---- */
  const MV_DG = {
    id: "dg", tag: "训练指标 · 对抗平衡",
    name: "D / G 对抗损失",
    formula: `L<sub>D</sub> = −[log D(x) + log(1−D(G(z)))]` +
      `　，　L<sub>G</sub> = −log D(G(z))`,
    intro: "训练过程监控指标，不是最终质量指标。理想状态下判别器难以区分真假，" +
      "D/G 损失在 ln2≈0.693 附近波动；D 过强会导致 G 梯度消失、G 损失上升。" +
      "可结合 D(real)/D(fake) 准确率观察是否失衡。",
    build(canvas, ctrl, read) {
      const draw = (strength) => {
        const W = 390, H = 222, x0 = 44, y0 = 28, cw = 320, ch = 140;
        const ln2 = Math.log(2);
        const dPts = [], gPts = [];
        let dLast = ln2, gLast = ln2;
        for (let i = 0; i <= 60; i++) {
          const osc = Math.sin(i / 4.5) * 0.06 * (1 - i / 80);
          dLast = mvClamp(ln2 - strength * 0.32 + osc, 0.05, 1.5);
          gLast = mvClamp(ln2 + strength * 0.32 - osc, 0.05, 1.5);
          const px = x0 + i / 60 * cw;
          dPts.push(`${px},${y0 + ch - dLast / 1.5 * ch}`);
          gPts.push(`${px},${y0 + ch - gLast / 1.5 * ch}`);
        }
        let s = mvTxt(x0, 16, "训练损失曲线（示意）", "#172033", 11);
        s += mvLn(x0, y0 + ch, x0 + cw, y0 + ch, "#d9dfeb");
        s += mvLn(x0, y0, x0, y0 + ch, "#d9dfeb");
        s += mvLn(x0, y0 + ch - ln2 / 1.5 * ch, x0 + cw,
          y0 + ch - ln2 / 1.5 * ch, "#94a3b8", 1, "5 4");
        s += mvTxt(x0 + cw, y0 + ch - ln2 / 1.5 * ch - 5,
          "平衡线 ln2 ≈ 0.693", "#66708a", 9, "end");
        s += mvPoly(dPts.join(" "), "#4f46e5", null, 2.2);
        s += mvPoly(gPts.join(" "), "#0f9d58", null, 2.2);
        const realAcc = mvClamp(0.5 + strength * 0.42, 0.02, 0.99);
        const fakeAcc = mvClamp(0.5 - strength * 0.42, 0.02, 0.99);
        canvas.innerHTML = mvSvg(W, H, s);
        read.innerHTML = mvStat("D loss", dLast.toFixed(3)) +
          mvStat("G loss", gLast.toFixed(3)) +
          mvStat("D(real)", realAcc.toFixed(2)) +
          mvStat("D(fake)", fakeAcc.toFixed(2)) +
          mvStat("平衡点", "ln2 ≈ 0.693");
      };
      ctrl.innerHTML = mvSlider("mvDgStrength", -1, 1, 0.01, 0,
        "判别器相对强度（负=G强，正=D强）");
      mvBindSlider(ctrl, "mvDgStrength", draw, (v) => v.toFixed(2));
    },
  };

  /* ---- 重构 / 翻译 / 循环损失 ---- */
  const MV_RECON = {
    id: "recon", tag: "训练指标 · 自编码/翻译",
    name: "重构 / 内容 / 循环损失",
    formula: `L<sub>recon</sub> = ${mvFrac("1", "N")}Σ|x−x̂|` +
      `　，　L<sub>cycle</sub> = ||G<sub>BA</sub>(G<sub>AB</sub>(x))−x||<sub>1</sub>` +
      `　，　L<sub>content</sub> = MSE(SR(lr), hr)`,
    intro: "自编码器族（AE/DAE/VAE/AAE）关注重构误差；pix2pix 使用 L1 + 对抗损失；" +
      "CycleGAN 使用循环一致性 + 身份损失；SRGAN 使用内容/感知损失。均为越低越好，" +
      "与对抗损失共同决定最终效果。",
    build(canvas, ctrl, read) {
      const draw = (err) => {
        const rr = mvRand(71);
        const base = Array.from({ length: 64 }, () => 30 + rr() * 190);
        const target = base.map((v) => mvClamp(v * 0.85 + 25, 0, 255));
        const out = target.map((v) => mvClamp(v + (rr() - 0.5) * err * 180, 0, 255));
        const W = 470, H = 200, cell = 11;
        let s = mvTxt(38, 16, "输入", "#172033", 10) +
          mvTxt(154, 16, "目标", "#172033", 10) +
          mvTxt(270, 16, "输出 / 重建", "#172033", 10);
        for (let i = 0; i < 64; i++) {
          const x = i % 8, y = Math.floor(i / 8);
          s += mvRect(38 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvGray(base[i]));
          s += mvRect(154 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvGray(target[i]));
          s += mvRect(270 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvGray(out[i]));
          s += mvRect(270 + 96 + x * cell, 26 + y * cell, cell - 1, cell - 1,
            mvHeat(Math.abs(target[i] - out[i]) / 255 * 2));
        }
        s += mvTxt(270 + 96, 16, "误差图", "#172033", 10);
        canvas.innerHTML = mvSvg(W, H, s);
        const l1 = err * 0.32;
        const content = err * 0.22;
        const cycle = err * 0.52;
        read.innerHTML = mvStat("L1 / 重构", l1.toFixed(3)) +
          mvStat("Content", content.toFixed(3)) +
          mvStat("Cycle", cycle.toFixed(3)) +
          mvStat("方向", "越低越好");
      };
      ctrl.innerHTML = mvSlider("mvReconErr", 0, 1, 0.01, 0.12,
        "输出误差程度");
      mvBindSlider(ctrl, "mvReconErr", draw, (v) => v.toFixed(2));
    },
  };

  const MV_SECTIONS = [
    { label: "测试指标 · 图像质量", metrics: [MV_PSNR, MV_SSIM, MV_MSE, MV_FID, MV_IS] },
    { label: "训练指标 · 对抗与重建", metrics: [MV_DG, MV_RECON] },
  ];

  function mvBuildCard(m) {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML =
      `<div class="mv-head"><h4>${esc(m.name)}</h4>` +
      `<span class="mv-tag">${esc(m.tag)}</span></div>` +
      `<div class="mv-body"><div class="mv-doc">` +
      `<div class="mv-formula">${m.formula}</div>` +
      `<p class="mv-intro">${esc(m.intro)}</p></div>` +
      `<div class="mv-viz"><div class="mv-canvas" id="mvCanvas_${m.id}"></div>` +
      `<div class="mv-ctrl" id="mvCtrl_${m.id}"></div>` +
      `<div class="mv-readout" id="mvRead_${m.id}"></div></div></div>`;
    m.build(card.querySelector(`#mvCanvas_${m.id}`),
      card.querySelector(`#mvCtrl_${m.id}`),
      card.querySelector(`#mvRead_${m.id}`));
    return card;
  }

  function mvSummaryTable() {
    const rows = [
      ["PSNR", "dB，通常 20–40", "越高越好", "重构 / 翻译 / 超分"],
      ["SSIM", "通常 0–1", "越接近 1 越好", "结构/纹理保持"],
      ["MSE / MAE", "≥0", "越低越好", "像素误差、训练损失"],
      ["FID", "≥0", "越低越好", "生成分布（需 Inception）"],
      ["IS", "≥1", "越高越好", "清晰度 + 多样性（需 Inception）"],
      ["D / G loss", "围绕 ln2", "看平衡", "对抗训练监控"],
      ["重构/内容/循环", "≥0", "越低越好", "AE / pix2pix / CycleGAN / SRGAN"],
    ];
    return `<div class="mv-summary"><h3>指标速查</h3><div class="table-wrap">` +
      `<table class="table"><thead><tr><th>指标</th><th>范围</th>` +
      `<th>方向</th><th>适用</th></tr></thead><tbody>` +
      rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`)
        .join("") + `</tbody></table></div></div>`;
  }

  function initMetricsPanel(force) {
    const box = $("metricsInfo");
    if (!box) return;
    if (_mvBuilt && !force) return;
    _mvBuilt = true;
    box.innerHTML = mvSummaryTable();
    for (const sec of MV_SECTIONS) {
      const el = document.createElement("div");
      el.className = "mv-section";
      el.innerHTML = `<h3>${esc(sec.label)}</h3>`;
      const grid = document.createElement("div");
      grid.className = "mv-grid";
      el.appendChild(grid);
      box.appendChild(el);
      for (const m of sec.metrics) grid.appendChild(mvBuildCard(m));
    }
  }

  function loadMetricsInfo() {
    initMetricsPanel();
  }

  function renderLearning() {
    if (!S.options) return;
    const map = S.options.learning_map || [];
    const algos = S.options.algorithms || S.options.models || [];
    const byName = {}; algos.forEach((a) => { byName[a.name] = a; });
    $("learningMap").innerHTML = map.map((stage, i) => `
      <div class="learning-stage">
        <h4>${i + 1}. ${esc(stage.stage)}</h4>
        <div class="hint">${esc(stage.desc)}</div>
        <div class="algo-chips">${stage.algorithms.map((n) =>
          `<span title="${esc((byName[n] || {}).desc || "")}">${esc((byName[n] || {}).label || n)}</span>`).join("")}</div>
      </div>`).join("");
    $("algorithmCatalog").innerHTML = algos.map((a) => `
      <div class="algo-card">
        <h4>${esc(a.label)}</h4>
        <span class="tag">${esc(a.family)} · ${esc(a.kind)}</span>
        <p>${esc(a.desc)}</p>
      </div>`).join("");

    const res = S.options.learning_resources || {};
    const platLabel = { csdn: "CSDN", bilibili: "Bilibili", space: "主页" };
    $("learningProfiles").innerHTML = (res.profiles || []).map((p) => `
      <a class="resource-profile ${esc(p.platform)}" href="${esc(p.url)}"
         target="_blank" rel="noopener">
        <span class="resource-badge ${esc(p.platform)}">${esc(platLabel[p.platform] || p.platform)}</span>
        ${esc(p.label)} <span class="resource-arrow">→</span>
      </a>`).join("");
    const groups = {};
    (res.items || []).forEach((it) => {
      const g = it.group || "其他";
      (groups[g] = groups[g] || []).push(it);
    });
    $("learningResources").innerHTML = Object.keys(groups).map((g) => `
      <div class="resource-group">
        <h4>${esc(g)}</h4>
        <div class="resource-grid">
          ${groups[g].map((it) => `
            <a class="resource-card ${esc(it.platform)}" href="${esc(it.url)}"
               target="_blank" rel="noopener">
              <div class="resource-head">
                <span class="resource-badge ${esc(it.platform)}">${esc(platLabel[it.platform] || it.platform)}</span>
                <span class="resource-title">${esc(it.title)}</span>
              </div>
              <p class="resource-desc">${esc(it.desc || "")}</p>
              <div class="resource-tags">${(it.tags || []).map((t) =>
                `<span>${esc(t)}</span>`).join("")}</div>
              <span class="resource-open">打开链接 →</span>
            </a>`).join("")}
        </div>
      </div>`).join("");
  }

  // ---------------------------------------------------------------- events
  function bindEvents() {
    $("themeSelect").addEventListener("change", (e) => applyTheme(e.target.value));
    $("cvTaskSelect").addEventListener("change", onCategoryChange);
    $("algorithmSelect").addEventListener("change", () => {
      applyAlgorithmDefaults(); updateAlgorithmDesc();
    });
    $("datasetSelect").addEventListener("change", updateDatasetFields);
    $("uploadedDatasetSelect").addEventListener("change", (e) => {
      if (e.target.value) $("datasetPath").value = e.target.value;
    });
    $("btnStartTrain").addEventListener("click", startTrain);
    $("btnStopTrain").addEventListener("click", async () => {
      if (!S.currentTaskId) return;
      try { await api(`/api/gan/train/tasks/${S.currentTaskId}/stop`, { method: "POST" }); toast("已发送停止请求"); }
      catch (e) { toast(e.message, true); }
    });
    $("btnRefreshTasks").addEventListener("click", refreshTasks);

    $("inferWeightFile").addEventListener("change", () => readFile($("inferWeightFile"), () => {}));
    $("inferImage").addEventListener("change", () => readFile($("inferImage"), (b64) => {
      S.inferB64 = b64; const img = $("inferImagePreview");
      img.src = b64; img.style.display = "";
    }));
    $("inferSourceMode").addEventListener("change", updateInferSourceFields);
    $("inferFolderSelect").addEventListener("change", (e) => {
      if (e.target.value) $("inferFolderPath").value = e.target.value;
    });
    $("inferSave").addEventListener("change", updateInferSourceFields);
    $("btnDownloadInfer").addEventListener("click", downloadInferResult);
    $("btnGenerate").addEventListener("click", runGenerate);
    $("btnLatentWalk").addEventListener("click", runLatentWalk);
    $("btnDiffForward").addEventListener("click", runDiffForward);
    $("btnDiffDenoise").addEventListener("click", runDiffDenoise);

    $("btnExportOnnx").addEventListener("click", exportOnnx);
    $("btnRefreshOnnx").addEventListener("click", refreshOnnx);
    $("onnxInferFile").addEventListener("change", () => readFile($("onnxInferFile"), (b64) => { S.onnxB64 = b64; }));
    $("btnOnnxInfer").addEventListener("click", runOnnxInfer);

    $("btnStartTest").addEventListener("click", startTest);
    $("btnStopTest").addEventListener("click", async () => {
      if (!S.testTaskId) return;
      try { await api(`/api/gan/train/tasks/${S.testTaskId}/stop`, { method: "POST" }); toast("已发送停止请求"); }
      catch (e) { toast(e.message, true); }
    });

    $("btnRefreshUploads").addEventListener("click", refreshUploads);
    $("dsSelectAll").addEventListener("change", (e) => setBatchAll("ds", e.target.checked));
    $("btnBatchDeleteDatasets").addEventListener("click", batchDeleteDatasets);
    $("weightSelectAll").addEventListener("change", (e) => setBatchAll("weight", e.target.checked));
    $("btnBatchDeleteWeights").addEventListener("click", batchDeleteWeights);
    $("builtinSelectAll").addEventListener("change", (e) => setBatchAll("builtin", e.target.checked));
    $("btnBatchDeleteBuiltin").addEventListener("click", batchDeleteBuiltin);
    $("treeDatasetSelect").addEventListener("change", browseTree);
    $("btnRefreshTree").addEventListener("click", browseTree);
    $("btnCollapseTree").addEventListener("click", browseTree);
    $("btnAnalyzeFormat").addEventListener("click", analyzeDatasetFormat);
    $("formatDatasetSelect").addEventListener("change", analyzeDatasetFormat);
    $("btnRefreshPrep").addEventListener("click", refreshPrepTasks);
    $("btnRunPreprocess").addEventListener("click", runPreprocess);
    $("btnLoadGallery").addEventListener("click", loadVisGallery);
    $("visSourceMode").addEventListener("change", updateVisSourceFields);
    $("visImageFile").addEventListener("change", () => readFile(
      $("visImageFile"), (b64) => { S.visB64 = b64; }));
    $("visSave").addEventListener("change", updateVisSourceFields);
    $("btnDownloadVis").addEventListener("click", downloadVisResult);
    $("visDatasetSelect").addEventListener("change", (e) => {
      if (!e.target.value) return;
      $("visPath").value = e.target.value;
      loadVisGallery();
    });
    $("btnLoadTaskGallery").addEventListener("click", loadTaskGallery);

    $("btnRefreshSys").addEventListener("click", loadSystem);
    $("btnClearSysLogs").addEventListener("click", async () => {
      try { await api("/api/system/logs/clear", { method: "POST" }); $("sysLog").textContent = "（暂无日志）"; }
      catch (e) { toast(e.message, true); }
    });
    $("btnGpuClear").addEventListener("click", async () => {
      try { const r = await api("/api/system/gpu/clear", { method: "POST" }); toast(r.ok ? "CUDA 缓存已清理" : "CUDA 不可用"); }
      catch (e) { toast(e.message, true); }
    });

    $("btnSaveProxy").addEventListener("click", async () => {
      try { await api("/api/system/proxy", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(proxyConfig()) }); toast("代理配置已保存并应用"); }
      catch (e) { toast(e.message, true); }
    });
    $("btnTestProxy").addEventListener("click", async () => {
      $("proxyStatus").textContent = "测试中…";
      try {
        const r = await api("/api/system/proxy/test", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ config: proxyConfig(), url: "https://www.baidu.com", timeout: 8 }),
        });
        $("proxyStatus").textContent = r.ok
          ? `连通成功 · HTTP ${r.status} · ${r.latency_ms} ms · ${r.proxy}`
          : `连接失败 · ${r.error || "-"}（${r.latency_ms} ms）`;
      } catch (e) { $("proxyStatus").textContent = ""; toast(e.message, true); }
    });

    // 文件上传（训练页 / 数据页 / 推理权重）
    async function doUpload(inputId, statusId, url, okMsg, after) {
      const input = $(inputId);
      if (!input.files || !input.files.length) { toast("请选择文件", true); return; }
      if (statusId) $(statusId).textContent = "上传中…";
      try {
        const r = await uploadFile(url, input.files[0]);
        if (statusId) $(statusId).textContent = `${okMsg}：${r.name || ""}`;
        input.value = ""; toast(okMsg); await refreshUploads();
        if (after) after(r);
      } catch (e) { if (statusId) $(statusId).textContent = ""; toast("上传失败: " + e.message, true); }
    }
    $("btnUploadDataset").addEventListener("click", () => doUpload("datasetFile", "datasetUploadStatus", "/api/upload/dataset", "数据集上传成功", (r) => {
      $("datasetPath").value = r.name; $("uploadedDatasetSelect").value = r.name;
    }));
    $("btnUploadDataDataset").addEventListener("click", () => doUpload("dataDatasetFile", "dataDatasetStatus", "/api/upload/dataset", "数据集上传成功"));
    $("btnUploadDataWeight").addEventListener("click", () => doUpload("dataWeightFile", "dataWeightStatus", "/api/upload/model", "权重上传成功"));
    $("inferWeightSelect").addEventListener("change", (e) => {
      syncInferAlgorithmFromWeight(e.target.value);
    });
    $("deployWeightSelect").addEventListener("change", (e) => {
      syncAlgorithmSelect("deployAlgorithmSelect", e.target.value, "", true);
    });
    $("testWeightSelect").addEventListener("change", (e) => {
      syncAlgorithmSelect("testAlgorithmSelect", e.target.value, "", true);
    });
    $("testSave").addEventListener("change", () => {
      $("testSaveDir").disabled = !$("testSave").checked;
    });
    $("btnUploadInferWeight").addEventListener("click", () => doUpload("inferWeightFile", "inferWeightHint", "/api/upload/model", "权重上传成功", (r) => {
      $("inferWeightSelect").value = r.path;
      const cfg = r.config || {};
      let algo = cfg.model || cfg.name || "";
      if (!algo) algo = syncInferAlgorithmFromWeight(r.path, true);
      if (algo) {
        $("inferAlgorithmSelect").value = algo;
        const meta = algoMeta(algo);
        $("inferWeightHint").textContent =
          `已上传，算法：${meta ? meta.label : algo}（如不符请手动选择）`;
      } else {
        $("inferWeightHint").textContent =
          "已上传。未能从文件名识别算法，请手动选择训练该权重所用算法";
      }
    }));
    $("btnUploadInitWeight").addEventListener("click", () => doUpload("initWeightFile", "initWeightHint", "/api/upload/model", "预训练权重上传成功", (r) => {
      $("initWeightSelect").value = r.path;
    }));

    window.addEventListener("resize", () => {
      const t = S.tasks.find((x) => x.id === S.currentTaskId);
      if (t) drawChart((t.live_history && t.live_history.length) ? t.live_history : (t.history || []));
    });
    S.logTimer = setInterval(() => {
      if ($("panel-system").classList.contains("active")) loadSystemLogs();
    }, 3000);
  }

  // ---------------------------------------------------------------- boot
  async function boot() {
    setupNav();
    bindEvents();
    applyTheme(document.documentElement.getAttribute("data-theme") || "light",
      false);
    drawChart([]);
    updateInferSourceFields();
    updateVisSourceFields();
    try {
      await loadOptions();
      await refreshUploads();
      await refreshTasks();
      await refreshOnnx();
      await loadSystem();
      await loadProxy();
      const running = S.tasks.find((t) => t.kind === "gan_train" && isActive(t));
      if (running) viewTask(running.id);
      else if (S.tasks.length) {
        const t = S.tasks.find((x) => x.kind === "gan_train");
        if (t) viewTask(t.id);
      }
    } catch (e) {
      toast("初始化失败: " + e.message, true);
      console.error(e);
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();

"use strict";

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const paths = {
  spark: "M10 3c1 6 2 7 8 8-6 1-7 2-8 9-1-7-2-8-8-9 6-1 7-2 8-8ZM19 2v5m-2.5-2.5h5M19 16v5m-2.5-2.5h5",
  settings: "m10 2-.7 2.7-2 .9-2.6-.9-2 3.5 2 1.8v3l-2 1.8 2 3.5 2.6-.9 2 .9.7 2.7h4l.7-2.7 2-.9 2.6.9 2-3.5-2-1.8v-3l2-1.8-2-3.5-2.6.9-2-.9L14 2Zm5.3 9.5a3.3 3.3 0 1 1-6.6 0 3.3 3.3 0 1 1 6.6 0",
  pen: "m4 16 13-13a2 2 0 0 1 3 3L7 19l-5 2 2-5ZM15 5l3 3M13 21h8",
  controls: "M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0Z",
  sliders: "M3 5h18M3 12h10M3 19h8M18 10l1 4 4 1-4 1-1 4-1-4-4-1 4-1Z",
  folder: "M3 5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 10h18",
  gallery: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 18l5-5 3 3 5-6 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0Z",
  star: "m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3l-5.6 2.9 1.1-6.2L3 9.6l6.200-.9Z",
  check: "m4 12 5 5L20 6",
  refresh: "M20 5v6h-6M4 19v-6h6M20 11a8 8 0 0 0-15-3m-1 5a8 8 0 0 0 15 3",
  shuffle: "M3 6h2c6 0 7 12 13 12h3m-3-3 3 3-3 3M3 18h2q2 0 4-3m6-7q1-2 4-2h2m-3-3 3 3-3 3",
  expand:"M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  cube:"m12 2 9 5v10l-9 5-9-5V7ZM3 7l9 5 9-5M12 12v10",
  trash:"M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6",
  x:"m6 6 12 12M6 18 18 6", left:"m15 6-6 6 6 6", right:"m9 6 6 6-6 6", down:"m6 9 6 6 6-6"
};
function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns,"svg");
  const path = document.createElementNS(ns,"path");
  for (const [k,v] of Object.entries({viewBox:"0 0 24 24", fill:"none", stroke:"currentColor",
      "stroke-linecap":"round", "stroke-linejoin":"round", "stroke-width":"1.75", "aria-hidden":"true"})) {
    svg.setAttribute(k,v);
  }
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}
for (const root of [document, $("#candidate").content]) {
  root.querySelectorAll("[data-icon]").forEach(node => node.replaceWith(icon(node.dataset.icon)));
}

const preset = "One isolated subject, full silhouette visible in a three-quarter view. Leave a small margin around it. Even studio light, crisp edges and a plain white background. No lettering, scenery or props.";
const examples = [
  "A chestnut Highland cow with two cream horns, full body in a three-quarter side view. All four hooves visible and separated. Soft studio light, sharp silhouette and a plain white background.",
  "A single terracotta water jug with a large arched handle, opening clearly visible. Centered in a three-quarter view, soft light on white, entire jug in frame.",
  "An antique brass lantern with a raised arch handle. Whole object in view, clear gap inside the handle, soft studio lighting on a clean white background."
];
const instructions = [
  "Make both horns twice as long, preserving their natural curve. Keep the face, pose, coat markings, camera angle and background unchanged.",
  "Change the main material to glazed blue ceramic. Keep the shape, proportions and camera angle unchanged.",
  "Remove the background and replace it with pure white. Preserve the subject and all its details."
];
const profiles = {
  balanced:"Qwen3 runs on the CPU. Klein and the VAE use the GPU.",
  staged:"Qwen3, Klein and the VAE run on the GPU. Text and VAE weights are staged from system RAM.",
  low:"Only Klein runs on the GPU. Try this first for edits on a 6 GB card.",
  auto:"Let the runtime choose where to run each component.",
  cpu:"Run all components on the CPU. This may take much longer."
};

let library, tab = "images", starredOnly = false, editing = false, source = null, current = null, compare = null;
let running = null, timer, toastTimer, sampleIndex = 0, pending = false, requestId = 0, mask = null;
let activePreset = null, presets = [];
let historyOffset = 0, historySeen, draftKey, drafts = {}, settingsRevision, viewerRevision;
let tagFilter = "", selecting = false, lastPicked = null, bulkBusy = false;
const selected = new Set();
const SIZE = 512;  // Every image and octree uses this size.
const items = () => tab === "images" && library?.items || [];
const value = id => Number($(id + " [aria-pressed=true]").value);
const press = (node,on) => node.setAttribute("aria-pressed", String(on));
const scrollToPanel = node => node.scrollIntoView({block:"start",behavior:"instant"});
const isNarrow = () => window.matchMedia("(max-width:790px)").matches;
const numbers = ["chunk_size","vram_gib","ram_gib","steps","cfg","threads","reference_size"];
const switches = ["auto_split","measure","cache","sequential","tile_vae","low_ram"];
const modeKey = () => editing ? "edit" : "create";

async function request(path, data, mime, revision = library?.revision) {
  const response = await fetch("/api/" + path, data === undefined ? {} : {
    method:"POST", headers:{"Content-Type":mime || "application/json","X-Maquette-Revision":revision || ""},
    body:mime ? data : JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) {
    if (response.status === 409 && data !== undefined) await refresh();
    throw Object.assign(new Error(result.error || "Request failed."), {status:response.status});
  }
  return result;
}
function error(reason) {
  $("#error span").textContent = reason.message || String(reason);
  $("#error").hidden = false;
  $("#error").scrollIntoView({block:"nearest"});
}
function toast(message) {
  clearTimeout(toastTimer);
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  toastTimer = setTimeout(() => $("#toast").hidden = true, 4300);
}
function pick(id, n) {
  $$(id + " button").forEach(button => press(button, Number(button.value) === n));
}
function count() {
  return $("#wideCount").hidden ? value("#count") : Number($("#batchCount").value);
}
function setCount(n) {
  const max = library?.settings.max_batch ?? 6;
  const quick = $$("#count button");
  const selected = Math.min(max, Math.max(1, Number.isInteger(n) ? n : 1));
  $("#batchLimit").textContent = "Max "+max;
  $("#count").hidden = max > quick.length;
  $("#wideCount").hidden = !$("#count").hidden;
  for (const button of quick) button.hidden = Number(button.value) > max;
  if (max > quick.length) {
    const field = $("#batchCount");
    if (field.children.length !== max)
      field.replaceChildren(...Array.from({length:max},(_,i) => new Option(String(i+1),String(i+1))));
    field.value = String(selected);
  } else {
    pick("#count",selected);
  }
}
function options() {
  const data = {profile:$("#profile").value};
  for (const id of numbers) data[id] = $("#"+id).value === "" ? null : Number($("#"+id).value);
  for (const id of switches) data[id] = $("#"+id).checked;

  return data;
}
function saveDraft() {
  if (!draftKey) return;
  drafts[modeKey()] = {prompt:$("#prompt").value, model:$("#model").value, seed:$("#seed").value,
    size:SIZE, count:count()};
  try {
    localStorage.setItem(draftKey, JSON.stringify({drafts,editing,activePreset,source:source?.id,mask,options:{...options(),cache:$("#cache").disabled || $("#cache").checked}}));
  } catch { /* Private browsing may disable storage. */ }
}
async function restore() {
  draftKey = "maquette.v1."+library.workspace;
  let saved;
  try {
    const stored = JSON.parse(localStorage.getItem(draftKey+".presets"));
    if (Array.isArray(stored)) presets = stored;
  } catch {}
  try {saved = JSON.parse(localStorage.getItem(draftKey));} catch {}
  if (saved?.drafts && saved.options && saved.options.profile in profiles) {
    drafts = saved.drafts;
    activePreset = presets.find(p=>p.name===saved.activePreset?.name) || null;
    $("#profile").value = saved.options.profile;
    for (const id of numbers) $("#"+id).value = saved.options[id] ?? (id==="chunk_size" ? "0" : "");
    for (const id of switches) $("#"+id).checked = !!saved.options[id];
    if (saved.source) {
      try {
        source = await request("picture/"+saved.source);
        mask = saved.mask || null;
      } catch {toast("The saved reference changed or moved. Select it again.");}
    }
  }
  mode(!!saved?.editing,null,true);
}
function cacheInfo(engine) {
  if (!engine) return;
  const model = engine.loaded;
  $("#cacheStatus").textContent = !engine.available ? "Cache unavailable · run uv run maquette image setup" :
    model ? (model.ready ? "Loaded · " : "Loading · ") + model.model + " · " + model.profile : "No model loaded";
  $("#cacheStatus").classList.toggle("ready", !!model?.ready);
  $("#cacheStatus").hidden = !engine.available;
  $("#unload").hidden = !model;
  $("#unload").disabled = !!running || pending;
  $("#cache").disabled = !engine.available;
  if (!engine.available) $("#cache").checked = false;
}
function timing(s) {
  return [s.seconds_for_batch != null && s.seconds_for_batch+"s per batch",
    s.retries && s.retries+" memory retries", s.cache && "Cache "+s.cache, s.gpu0_peak_mib && "GPU 0 total peak "+s.gpu0_peak_mib+" MiB",
    s.engine_peak_mib && "Engine RAM peak "+s.engine_peak_mib+" MiB"].filter(Boolean).join(" · ");
}
function update() {
  const n = count();
  const settings = activePreset || library?.settings;
  $("#activePreset").hidden = !activePreset;
  $("#activePreset span").textContent = activePreset ? activePreset.name+" · system prompt" : "";
  $("#chunk_size").disabled = $("#auto_split").disabled = $("#sequential").checked;
  const chunk = $("#sequential").checked ? 1 : Math.min(n, Number($("#chunk_size").value) || n);
  $("#splitHelp").textContent = n > chunk ?
    Math.ceil(n / chunk)+" calls for "+n+" images. Completed groups are saved. Keep caching on to reuse weights." :
    "Each smaller call starts at the next seed. A split can change the results.";
  const enabled = !!settings?.system && (!editing || settings.apply_edits);
  $("#systemState").textContent = enabled ? "On" : "Off";
  $("#systemState").classList.toggle("active", enabled);
  const profile = $("#profile").value;
  $("#profileHelp").textContent = profiles[profile];
  $("#activeProfile").textContent = ({low:"Low VRAM",staged:"GPU text",balanced:"Balanced",auto:"Auto",cpu:"CPU"})[profile];
  $("#vram_gib").disabled = profile === "cpu";
  const cap = library?.limits.low_ram_gib ?? 4;
  const budget = Math.min(Number($("#ram_gib").value) || cap, cap);
  $("#ramHelp").textContent = $("#low_ram").checked ?
    "Managed host weights limited to "+budget+" GiB. Low RAM applies the smaller of your limit and "+cap+" GiB." :
    "0 uses automatic placement. Low RAM caps managed host weights at "+cap+" GiB. Other allocations can use more RAM.";
  if ($("#low_ram").checked) $("#activeProfile").textContent += " · Low RAM";
  if ($("#model").value !== "klein-q4") $("#activeProfile").textContent += " · " + $("#model").selectedOptions[0].textContent.split(" · ").pop();
  $("#generate").disabled = pending || !library;
  $("#actionName").textContent = editing && !source ? "Choose an image" : running ? "Queue "+n+(editing ? " edit" : " image")+(n>1?"s":"") :
    editing ? (n === 1 ? "Apply edit" : "Create " + n + " edits") :
    (n === 1 ? "Generate image" : "Generate " + n + " images");
  $("#prompt").required = !editing || !!source;
  $("#paint").textContent = mask ? "Mask on · Adjust" : "Paint region";
  const model = $("#model").value;
  let warning = "";
  if (library && !library.binary) warning = "Run ./install.sh to add the image engine, then restart the studio.";
  else if (library?.missing.includes(model)) warning = "Download this model with uv run maquette image fetch --model " + model + ", then refresh.";
  $("#warning").textContent = warning;
  $("#warning").hidden = !warning;
  $("#unload").disabled = !!running || pending;
}
function mode(edit, pic = null, initial = false) {
  if (!initial) saveDraft();
  editing = edit;
  if (pic && pic.id !== source?.id) {
    source = pic;
    mask = null;
    drafts.edit = {model:pic.model || $("#model").value, size:SIZE, prompt:drafts.edit?.prompt || ""};
  }
  const d = drafts[modeKey()] || {};
  $("#prompt").value = d.prompt || "";
  $("#seed").value = d.seed ?? "";
  $("#model").value = ["klein-q4","klein-q5"].includes(d.model) ? d.model : "klein-q4";
  setCount(d.count || 1);
  press($("#editMode"), edit);
  press($("#createMode"), !edit);
  $("#source").hidden = !edit;
  $("#dropLabel").textContent = edit ? "Drop or browse for a reference" : "Add your own images";
  $("#choose").hidden = !!source;
  $("#sourceTools").hidden = $("#sourcePreview").hidden = $("#changeSource").hidden = !source;
  if (source) $("#sourcePreview img").src = "/thumb/" + source.id;
  $("#promptLabel").textContent = edit ? "Edit instruction" : "Prompt";
  $("#prompt").placeholder = edit ? "Describe what to change and what to keep…" : "Describe the image you want to create…";
  update();
  saveDraft();
  if (!initial && (pic || !edit)) {
    if (isNarrow() || $("aside").getBoundingClientRect().top < 0) scrollToPanel($("aside"));
    $("#prompt").focus({preventScroll:true});
  }
}
function selectTab(name) {
  tab = name;
  selected.clear();
  lastPicked = null;
  return refresh().catch(error);
}
function choose() {
  if (!library) return;
  selectTab("images");
  scrollToPanel($("article"));
  toast("Select Edit on an image.");
}
function setStar(button, item) {
  button.hidden = item.group === "archive";
  press(button, !!item.starred);
  button.title = item.starred ? "Remove star" : "Star";
  button.setAttribute("aria-label", button.title);
  button.onclick = () => star([item], !item.starred);
}
async function star(pictures, starred) {
  try {
    await request("star", {ids:pictures.map(i => i.id), starred});
    for (const pic of [...pictures, ...items()]) if (pictures.some(i => i.id === pic.id)) pic.starred = starred;
    if ($("#viewer").open) setStar($("#star"), current);
    await refresh();
  } catch (reason) {
    if ($("#viewer").open) $("#viewer").close();
    error(reason);
  }
}
function render() {
  if (!library) return;
  $$("[data-tab]").forEach(button => {
    const group = button.dataset.tab;
    press(button, tab === group);
    button.querySelector(".badge").textContent = group === "assets" ? library.asset_count :
      (library.counts.input || 0)+(library.counts.generated || 0);
  });
  $("#folderInfo").hidden = tab !== "assets";
  $("#folderInfo span").textContent = library.assets;
  $("#starFilter").hidden = tab === "assets";
  press($("#starFilter"), starredOnly);
  renderTagFilter();
  $("#meshOpen").hidden = tab !== "images" || !library.to_build;
  $("#meshOpen span").textContent = "Make 3D · "+library.to_build+" starred";
  $("#selectMode").hidden = tab === "assets";
  const pictures = items();
  $("#empty").hidden = !!pictures.length || (!!running && tab === "images" && running.kind !== "3d");
  const [title, help] = tagFilter ? ["Nothing here is tagged " + tagFilter, "Choose All tags above to see everything in this tab."] :
    tab === "assets" ? ["No 3D assets yet","Choose Make 3D on an image, or star several and build them together."] :
    starredOnly ? ["No starred images yet","Star the images you want to keep or turn into 3D."] :
    ["Your library is ready","Write a prompt, drop your own images here or start with one of these examples."];
  $("#empty h1").textContent = title;
  $("#empty p").textContent = help;
  $("#ideas").hidden = tab !== "images" || !!tagFilter || starredOnly;
  const cards = [];
  if (running && running.kind !== "3d" && tab === "images") {
    for (let i = 0; i < Math.min(running.count-(running.completed||0),6); i++) {
      const tile = document.createElement("div");
      tile.className = "waiting";
      tile.setAttribute("aria-hidden", "true");
      tile.append(icon("gallery"));
      cards.push(tile);
    }
  }
  let batch;
  for (const item of pictures) {
    if (item.count > 1 && item.batch && batch !== item.batch) {
      const heading = document.createElement("div");
      heading.className = "batchTitle";
      const title = document.createElement("span");
      title.textContent = item.model + " · Seed " + item.seed + " · " + item.prompt;
      const button = document.createElement("button");
      button.className = "link";
      button.textContent = "Review batch";
      button.onclick = () => show(item);
      heading.append(title,button);
      cards.push(heading);
    }
    batch = item.batch;
    const card = $("#candidate").content.firstElementChild.cloneNode(true);
    const img = card.querySelector("img");
    img.alt = item.prompt || item.name;
    img.src = "/thumb/" + item.id;
    card.querySelector(".caption span").textContent = item.group === "input" ? "Input · "+item.name : item.model ?
      [item.model, item.count>1 ? (item.batch_index+1)+" / "+item.count : "Seed "+item.seed, item.kind==="edit" && "Edit"].filter(Boolean).join(" · ") : item.warning || "";
    const preview = card.querySelector(".preview");
    preview.title = item.prompt || item.name;
    card.dataset.id = item.id;
    preview.onclick = event => selecting || event.ctrlKey || event.metaKey ? pickCard(item, event) : show(item);
    card.querySelector(".edit").onclick = () => mode(true,item);
    setStar(card.querySelector(".star"), item);
    const build = card.querySelector(".build3d");
    build.classList.toggle("built", !!item.asset);
    build.title = item.asset ? "Already built. Click to build it again." : "Build a 3D asset from this image";
    build.onclick = () => buildImages([item]);
    showTags(card.querySelector(".tags"), item.tags);
    card.querySelector(".delete").onclick = () => remove(item);
    cards.push(card);
  }
  $("#images").replaceChildren(...cards);
  $("#more").hidden = tab === "assets" || pictures.length >= library.total;
  renderAssets();
  syncSelection();
  update();
}
function setSelecting(on) {
  selecting = on;
  if (!on) selected.clear();
  lastPicked = null;
  syncSelection();
}
function pickCard(item, event) {
  selecting = true;
  const list = items();
  const from = list.findIndex(i => i.id === lastPicked), to = list.findIndex(i => i.id === item.id);
  if (event.shiftKey && from >= 0 && to >= 0) {
    for (const pic of list.slice(Math.min(from,to), Math.max(from,to)+1)) selected.add(pic.id);
  } else if (selected.has(item.id)) selected.delete(item.id);
  else selected.add(item.id);
  lastPicked = item.id;
  syncSelection();
}
function syncSelection() {
  const shown = items();
  const ids = new Set(shown.map(i => i.id));
  for (const id of [...selected]) if (!ids.has(id)) selected.delete(id);
  $("#images").classList.toggle("selecting", selecting);
  for (const card of $$("#images .card")) {
    const on = selected.has(card.dataset.id);
    card.classList.toggle("selected", on);
    const preview = card.querySelector(".preview");
    if (selecting) preview.setAttribute("aria-pressed", String(on));
    else preview.removeAttribute("aria-pressed");
  }
  press($("#selectMode"), selecting);
  $("#selectMode").textContent = selecting ? "Done" : "Select";
  $("#bulkBar").hidden = !selecting;
  if (bulkBusy) return;
  const chosen = shown.filter(i => selected.has(i.id));
  $("#bulkCount").textContent = chosen.length ? chosen.length + " selected" : "Click images to select them. Shift-click selects a range.";
  $("#bulkAll").textContent = library && library.total > shown.length ? "Select all shown" : "Select all";
  $("#bulkAll").disabled = chosen.length === shown.length;
  $("#bulkNone").disabled = !chosen.length;
  $("#bulkDelete .label").textContent = chosen.length ? "Delete " + chosen.length : "Delete";
  $("#bulkDelete").disabled = !chosen.length;
  $("#bulkStar .label").textContent = chosen.length && chosen.every(i => i.starred) ? "Remove star" : "Star";
  $("#bulkStar").disabled = !chosen.length;
  $("#bulkMesh").disabled = !chosen.length;
  $("#bulkMesh .label").textContent = chosen.length ? "Make 3D · " + chosen.length : "Make 3D";
  $("#bulkTagInput").disabled = !chosen.length;
  const counts = new Map();
  for (const item of chosen) for (const name of item.tags || []) counts.set(name, (counts.get(name) || 0) + 1);
  $("#bulkTags").replaceChildren(...[...counts].sort().map(([name, k]) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "tag";
    chip.textContent = name + (k < chosen.length ? " · " + k : "");
    chip.title = "Remove " + name + " from " + (k === 1 ? "1 selected image" : k + " selected images");
    chip.setAttribute("aria-label", chip.title);
    chip.append(icon("x"));
    chip.onclick = () => bulkTag([], [name]);
    return chip;
  }));
}
async function bulkTag(add, remove) {
  const ids = items().filter(i => selected.has(i.id)).map(i => i.id);
  if (!ids.length || bulkBusy) return;
  try {
    const result = await request("tags", {ids, add, remove});
    for (const pic of items()) if (Object.hasOwn(result.tags, pic.id)) pic.tags = result.tags[pic.id];
    await refresh();
    const n = ids.length === 1 ? "1 image" : ids.length + " images";
    toast(add.length ? "Added “" + add[0] + "” to " + n + "." : "Removed “" + remove[0] + "” from " + n + ".");
  } catch (reason) {error(reason);}
}
async function bulkDelete() {
  const chosen = items().filter(i => selected.has(i.id));
  if (!chosen.length) return;
  const n = chosen.length, plural = n === 1 ? "image" : "images";
  if (!confirm("Move " + n + " " + plural + " to the trash?" +
      (chosen.some(i => i.group === "input") ? " Some are input images." : "") +
      " You can restore them from your file manager's trash.")) return;
  bulkBusy = true;
  for (const id of ["#bulkDelete","#bulkStar","#bulkMesh","#bulkAll","#bulkNone","#selectMode","#bulkTagInput"]) $(id).disabled = true;
  const revision = library.revision, failed = [];
  let done = 0;
  for (const item of chosen) {
    $("#bulkCount").textContent = "Deleting " + (done + failed.length + 1) + " of " + n + "…";
    try {
      await request("delete", {id:item.id}, null, revision);
      done++;
      selected.delete(item.id);
      if (compare?.id === item.id) $("#clearCompare").onclick();
      if (source?.id === item.id) {source = null; mask = null; if (editing) mode(true);}
    } catch (reason) {
      failed.push(item.name + ": " + (reason.message || reason));
      if (reason.status === 409) break;
    }
  }
  bulkBusy = false;
  $("#selectMode").disabled = false;
  await refresh().catch(error);
  const summary = "Moved " + done + " to the trash";
  if (failed.length) error(new Error(summary + ". " + failed.length + " failed. " + failed.slice(0,3).join(" · ") + (failed.length > 3 ? " …" : "")));
  else toast(summary + ".");
}
async function refresh(more=false) {
  const id = ++requestId;
  if (tab === "assets") await loadAssets();
  const page = (offset, limit) => request("gallery?offset="+offset+"&limit="+limit+
    (starredOnly && tab === "images" ? "&starred=1" : "")+(tagFilter ? "&tag="+encodeURIComponent(tagFilter) : ""));
  // Reload as many images as are shown, so an update never folds the gallery.
  const shown = more ? 0 : items().length;
  const data = await page(more ? items().length : 0, Math.min(100, Math.max(36, shown)));
  while (id === requestId && data.items.length < Math.min(shown, data.total)) {
    const next = await page(data.items.length, 100);
    if (!next.items.length) break;
    data.items.push(...next.items.filter(item => !data.items.some(i => i.id === item.id)));
    if (next.items.length < 100) break;
  }
  if (id !== requestId) return;
  if (more && data.revision !== library.revision) return refresh();
  if (more) {
    const old = items();
    data.items = old.concat(data.items.filter(item => !old.some(i => i.id === item.id)));
  }
  const previous = count();
  if (tab === "assets") data.items = [];
  library = data;
  if (!draftKey) await restore();
  else {
    setCount(previous);
    if (count() !== previous) saveDraft();
  }
  jobs(data.status);
  if (data.status.state === "running" && !running) watch(data.status);
  cacheInfo(data.status.engine);
  $("#metrics").textContent = data.status.state === "running" ? "" :
    (data.status.state === "done" ? "" : timing(data.status) ? data.status.state+" · " : "") + timing(data.status);
  render();
}
function show(item) {
  current = item;
  viewerRevision = library.revision;
  const other = compare && compare.id !== item.id ? compare : null;
  const original = other || item.original;
  const figures = (original ? [original,item] : [item]).map(pic => {
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    img.src = "/image/" + pic.id;
    img.alt = pic.prompt || pic.name;
    figure.append(img);
    if (original) {
      const caption = document.createElement("figcaption");
      caption.textContent = other ? pic.model || pic.name : pic === item ? "Edit" : "Original";
      figure.append(caption);
    }
    return figure;
  });
  $("#large").replaceChildren(...figures);
  $("#large").classList.toggle("zoomed",false);
  $("#zoom").textContent = "Zoom in";
  $("#original").hidden = !original;
  $("#original").textContent = "Result only";
  $("#viewTitle").textContent = other ? "Compare images" : original ? "Compare edit" : "Image preview";
  $("#description").textContent = item.prompt || item.name;
  $("#meta").textContent = [item.model, item.size && item.size + " × " + item.size,
    item.seed != null && "Batch seed " + item.seed, item.count > 1 && "Image " + (item.batch_index + 1) + " of " + item.count,
    item.call_count===1 && item.count>1 && "Image seed "+item.call_seed, item.call_count>1 && "Call seed "+item.call_seed+" · "+item.call_count+" images",
    item.profile, item.low_ram && "Low RAM "+item.effective_ram_gib+" GiB",
    item.sequential && "One at a time", item.masked && "Masked",timing(item), item.system && "System prompt · " + item.system].filter(Boolean).join("  ·  ");
  const tooLarge = item.count > library.settings.max_batch;
  const warnings = [item.warning, item.replay_problem, item.remaining && item.remaining+" images remaining.", tooLarge && "Raise Maximum batch in Settings to "+item.count+" to replay this batch."].filter(Boolean);
  $("#viewWarning").hidden = !warnings.length;
  $("#viewWarning").textContent = warnings.join(" ");
  $("#download").href = "/image/" + item.id;
  $("#download").download = item.name;
  $("#reuse").hidden = !item.prompt || (item.kind==="edit" && !item.reference);
  $("#replay").hidden = !item.batch || $("#reuse").hidden;
  $("#replay").disabled = tooLarge || !!item.replay_problem || pending;
  $("#replay").textContent = running ? "Queue replay" : "Replay batch";
  $("#resume").hidden = !item.remaining || $("#replay").hidden;
  $("#resume").disabled = $("#replay").disabled || !!running;
  $("#resume").textContent = item.remaining ? "Resume · "+item.remaining+" left" : "Resume";
  $("#prev").disabled = $("#next").disabled = items().length < 2 || !items().some(i => i.id === item.id);
  $("#delete").hidden = $("#tagEditor").hidden = item.group === "archive";
  $("#tagInput").value = "";
  viewerTags(item);
  $("#star").hidden = $("#build3d").hidden = item.group === "archive";
  setStar($("#star"), item);
  if (!$("#viewer").open) $("#viewer").showModal();
}
function move(step) {
  const pictures = items();
  const index = pictures.findIndex(i => i.id === current.id);
  if (pictures.length) show(pictures[(index + step + pictures.length) % pictures.length]);
}
function renderTagFilter() {
  const tags = library.tags || [];
  const options = tags.map(t => new Option(t.name + " · " + t.count, t.name));
  if (tagFilter && !tags.some(t => t.name === tagFilter)) options.unshift(new Option(tagFilter + " · 0", tagFilter));
  $("#tagFilter").replaceChildren(new Option("All tags",""), ...options);
  $("#tagFilter").value = tagFilter;
  $("#tagFilter").hidden = !options.length;
  $("#tagOptions").replaceChildren(...tags.map(t => new Option(t.name)));
}
function showTags(box, tags, onRemove) {
  box.replaceChildren(...(tags || []).map(name => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "tag";
    chip.textContent = name;
    if (onRemove) {
      chip.title = "Remove tag " + name;
      chip.setAttribute("aria-label", chip.title);
      chip.append(icon("x"));
      chip.onclick = () => onRemove(name);
    } else {
      chip.title = "Show only images tagged " + name;
      chip.onclick = () => filterTag(name);
    }
    return chip;
  }));
  box.hidden = !box.children.length;
}
function viewerTags(item) {
  showTags($("#tagList"), item.tags, name => saveTags(item, (item.tags || []).filter(t => t !== name)));
}
function filterTag(name) {
  tagFilter = name;
  if ($("#viewer").open) $("#viewer").close();
  if ($("#assetDialog").open) $("#assetDialog").close();
  refresh().catch(error);
}
async function saveTags(item, tags) {
  try {
    const result = await request("tags", {id:item.id, tags});
    for (const pic of [item, ...items()]) if (pic.id === item.id) pic.tags = result.tags;
    if ($("#viewer").open && current?.id === item.id) viewerTags(item);
    await refresh();
  } catch (reason) {
    if (!$("#viewer").open) return error(reason);
    $("#viewWarning").textContent = reason.message || String(reason);
    $("#viewWarning").hidden = false;
  }
}
async function remove(item) {
  const note = item.group === "input" ? " It is one of your input images." : "";
  if (!confirm("Move " + item.name + " to the trash?" + note + " You can restore it from your file manager's trash.")) return;
  const fromViewer = $("#viewer").open && current?.id === item.id;
  const pictures = items(), index = pictures.findIndex(i => i.id === item.id);
  const next = fromViewer && index >= 0 && pictures.length > 1 ? pictures[(index + 1) % pictures.length].id : null;
  try {
    await request("delete", {id:item.id}, null, fromViewer ? viewerRevision : library.revision);
    if (compare?.id === item.id) $("#clearCompare").onclick();
    if (source?.id === item.id) {source = null; mask = null; if (editing) mode(true);}
    await refresh();
    const following = items().find(i => i.id === next);
    if (fromViewer) following ? show(following) : $("#viewer").close();
    toast("Moved " + item.name + " to the trash.");
  } catch (reason) {
    if ($("#viewer").open) $("#viewer").close();
    error(reason);
  }
}
function settings(focusSystem=false) {
  if (!library) return;
  const s = library.settings;
  settingsRevision = library.revision;
  $("#system").value = s.system;
  $("#applyEdits").checked = s.apply_edits;
  $("#maxBatch").max = library.limits.max_batch;
  $("#maxBatch").value = s.max_batch;
  $("#inputsPath").textContent = library.inputs;
  $("#generatedPath").textContent = library.generated;
  $("#assetsPath").textContent = library.assets;
  showMeshSettings(s.mesh);
  $("#prefError").hidden = true;
  $("#settings").showModal();
  if (focusSystem) $("#system").focus();
}
let lastQueue = "";
function jobs(status) {
  const waiting = status.queue || [], recent = status.recent || [];
  const key = JSON.stringify([waiting.map(j=>j.id),recent.map(j=>j.id)]);
  if (key === lastQueue) return;
  lastQueue = key;
  $("#queue").hidden = !waiting.length;
  $("#recent").hidden = !recent.length;
  $("#jobCount").textContent = recent.length;
  function row(job, index) {
    const node = document.createElement("div"), label = document.createElement("span");
    node.className = "line";
    const tag = job.state === "queued" ? "Queued "+(index+1) : job.state;
    label.textContent = [tag, job.kind, job.label, job.model,
      job.count+(job.kind === "3d" ? " asset(s)" : " image(s)"), job.message, timing(job)].filter(Boolean).join(" · ");
    node.append(label);
    if (job.state === "queued") {
      const remove = document.createElement("button");
      remove.className = "link";
      remove.textContent = "Remove";
      remove.onclick = async () => {
        remove.disabled = true;
        try {await request("cancel",{id:job.id}); await refresh();}
        catch (reason) {remove.disabled = false; error(reason);}
      };
      node.append(remove);
    }
    return node;
  }
  $("#queue").replaceChildren(...waiting.map(row));
  $("#jobList").replaceChildren(...recent.map(row));
}
function watch(status) {
  const advanced = running && running.id === status.id && status.completed > running.completed;
  const moved = status.kind === "3d" && (running?.id !== status.id || running.stage !== status.stage || running.position !== status.position);
  running = status;
  jobs(status);
  $("#activity").hidden = false;
  $("#metrics").textContent = "";
  $("#cancel").disabled = ["cancelling","saving"].includes(status.phase);
  const phase = {preparing:"Preparing",generating:"Generating",saving:"Saving",cancelling:"Cancelling",building:stageNames[status.stage] || "Building"}[status.phase];
  $("#buildBar").hidden = status.kind !== "3d";
  $("#buildBar").value = status.fraction || 0;
  const done = status.completed || 0;
  const target = Math.min(status.count, done + (status.chunk || 1));
  const task = status.kind === "3d" ? (status.position || plural(status.count, "asset")) : status.count === 1 ?
    "1 image" : (target > done+1 ? (done+1)+"–" : "")+target+"/"+status.count;
  $("#progress").textContent = [phase+" "+task, status.retries && status.retries+" memory retries",Math.floor(status.elapsed)+"s"].filter(Boolean).join(" · ");
  cacheInfo(status.engine);
  update();
  clearTimeout(timer);
  timer = setTimeout(poll, 800);
  if ((advanced && tab === "images") || (tab === "assets" && moved)) refresh().catch(error);
}
async function poll() {
  const id = running?.id;
  if (!id) return;
  let status;
  try {
    status = await request("status?id="+id);
  } catch (reason) {
    if (reason.status !== 400 && reason.status !== 403) {
      $("#progress").textContent = "Connection interrupted. Checking the same batch again…";
      timer = setTimeout(poll,2000);
      return;
    }
    error(reason);
  }
  if (running?.id !== id) return;
  if (status?.state === "running") return watch(status);
  running = null;
  $("#activity").hidden = true;
  if (status?.state === "error") error(new Error(status.message+
    (status.completed && status.kind !== "3d" ? " Open a saved result to resume." : "")));
  if (status?.state === "partial") error(new Error("Some 3D assets are incomplete. "+status.message));
  if (status?.state === "cancelled") toast(status.kind === "3d" ? "Cancelled. Finished stages are saved." : "Cancelled. Completed images are saved.");
  if (status?.state === "done") toast(status.kind === "3d" ? "Ready · " + plural(status.count, "3D asset") : "Ready · " + status.count + (status.count === 1 ? " image" : " images"));
  await refresh().catch(error);
  update();
}
async function start(path, payload) {
  if (pending || !library) return;
  $("#error").hidden = true;
  pending = true;
  update();
  try {
    const status = await request(path,{...payload,enqueue:true});
    if (status.state === "queued") {
      jobs(status);
      toast("Added to queue · "+status.queue.length+" waiting");
    } else {
      watch(status);
    }
    tab = "images";
    starredOnly = false;
    render();
    await refresh();
    if (isNarrow() || $("article").getBoundingClientRect().top < 0) scrollToPanel($("article"));
  } catch (reason) { error(reason); }
  finally {pending = false; update();}
}
$("#composer").onsubmit = async event => {
  event.preventDefault();
  if (!draftKey) return;
  if (editing && !source) return choose();
  saveDraft();
  const draft = drafts[modeKey()];
  const override = activePreset ? {system_override:!editing || activePreset.apply_edits ? activePreset.system : ""} : {};
  await start("generate",{...options(),...override,...draft,seed:draft.seed === "" ? null : Number(draft.seed),
    reference:editing ? source.id : null,mask:editing ? mask : null});
};
$("#preferences").onsubmit = async event => {
  event.preventDefault();
  try {
    await request("settings", {system:$("#system").value, apply_edits:$("#applyEdits").checked, mesh:meshSettings(),
      max_batch:Number($("#maxBatch").value)},null,settingsRevision);
    if (activePreset && (library.settings.system !== $("#system").value || library.settings.apply_edits !== $("#applyEdits").checked)) {
      activePreset = null;
      saveDraft();
    }
    $("#settings").close();
    await refresh();
    toast("Settings saved.");
  } catch (reason) {
    if (!$("#settings").open) return error(reason);
    $("#prefError").textContent = reason.message;
    $("#prefError").hidden = false;
  }
};
$("#createMode").onclick = () => mode(false);
$("#editMode").onclick = () => mode(true);
$("#choose").onclick = $("#changeSource").onclick = choose;
$("#sourcePreview").onclick = () => show(source);
$("#clearSource").onclick = () => {source = null; mask = null; mode(true);};
$("#systemOpen").onclick = () => activePreset ? openPresets() : settings(true);
$("#settingsOpen").onclick = () => settings();
$("#preset").onclick = () => {$("#system").value = preset;};
$("#random").onclick = () => {$("#seed").value = "";saveDraft();};
$("#composer").oninput = saveDraft;
$("#batchLimit").onclick = () => {if (library) {settings();$("#maxBatch").focus();}};
$("#useMax").onclick = () => {setCount(library.settings.max_batch);update();saveDraft();};
$("#sequential").onchange = $("#chunk_size").onchange = $("#model").onchange = $("#profile").onchange = $("#low_ram").onchange =
  $("#batchCount").onchange = $("#ram_gib").onchange = () => {update();saveDraft();};
$("#error button").onclick = () => {$("#error").hidden = true;};
$("#refresh").onclick = () => refresh().catch(error);
$("#more").onclick = () => refresh(true).catch(error);
$("#unload").onclick = async () => {
  $("#unload").disabled = true;
  try {cacheInfo(await request("unload",{}));toast("Model unloaded.");}
  catch (reason) {error(reason);update();}
};
$("#cache").onchange = () => {
  saveDraft();
  if (!$("#cache").checked && !running && !$("#unload").hidden) $("#unload").onclick();
};
$("#cancel").onclick = async () => {
  $("#cancel").disabled = true;
  try { await request("cancel",{id:running.id}); } catch (reason) {error(reason);}
};
$("#prev").onclick = () => move(-1);
$("#next").onclick = () => move(1);
$("#edit").onclick = () => {$("#viewer").close(); mode(true,current);};
$("#build3d").onclick = () => buildImages([current]);
$("#starFilter").onclick = () => {starredOnly = !starredOnly; refresh().catch(error);};
$("#delete").onclick = () => remove(current);
$("#tagFilter").onchange = () => filterTag($("#tagFilter").value);
$("#tagInput").onkeydown = event => {
  if (event.key !== "Enter" && event.key !== ",") return;
  event.preventDefault();
  const name = $("#tagInput").value.trim().toLowerCase().replace(/\s+/g," ");
  if (!name || !current) return;
  $("#tagInput").value = "";
  if (!(current.tags || []).includes(name)) saveTags(current, [...(current.tags || []), name]);
};
$("#reuse").onclick = () => {
  $("#viewer").close();
  mode(current.kind==="edit",current.original);
  $("#prompt").value = current.prompt;
  saveDraft();
};
$("#variations").onclick = () => {
  $("#viewer").close();
  mode(true,current);
  mask = null;
  $("#prompt").value = "Create a subtle variation of this image. Vary small details and surface texture while preserving the subject, silhouette, pose, viewpoint, lighting and background.";
  $("#seed").value = "";
  setCount(Math.min(3,library.settings.max_batch));
  saveDraft();
  update();
  toast("Guided edit with fresh seeds. Adjust the instruction before generating.");
};
$("#resume").onclick = () => {
  $("#viewer").close();
  return start("replay",{id:current.id,resume:true});
};
$("#replay").onclick = () => {
  $("#viewer").close();
  return start("replay",{id:current.id});
};
$("#zoom").onclick = () => {
  const enabled = $("#zoom").textContent === "Zoom in";
  $("#large").classList.toggle("zoomed",enabled);
  $("#zoom").textContent = enabled ? "Fit image" : "Zoom in";
};
$("#original").onclick = () => {
  const left = $("#large").firstElementChild;
  left.hidden = !left.hidden;
  $("#original").textContent = left.hidden ? "Show both" : "Result only";
};
$("#compare").onclick = () => {
  compare = current;
  $("#viewer").close();
  $("#compareBar span").textContent = "Comparing with " + (compare.model || compare.name) + ". Open a second image.";
  $("#compareBar").hidden = false;
};
$("#clearCompare").onclick = () => {compare = null;$("#compareBar").hidden = true;};
async function historyPage(reset) {
  if (reset) {
    historyOffset = 0;
    historySeen = new Set();
    $("#historyList").replaceChildren();
  }
  const page = await request("gallery?group=generated&offset="+historyOffset);
  for (const pic of page.items) {
    if (!pic.prompt || historySeen.has(pic.batch || pic.id)) continue;
    historySeen.add(pic.batch || pic.id);
    const row = document.createElement("button"), note = document.createElement("small");
    note.textContent = [pic.kind, pic.model, "Seed "+pic.seed].join(" · ");
    row.append(note,pic.prompt);
    row.onclick = () => {$("#historyDialog").close();show(pic);};
    $("#historyList").append(row);
  }
  historyOffset += page.items.length;
  $("#historyMore").hidden = historyOffset >= page.total;
  if (!historySeen.size) $("#historyList").textContent = "No saved prompts yet.";
  if (!$("#historyDialog").open) $("#historyDialog").showModal();
}
$("#history").onclick = () => historyPage(true).catch(error);
$("#historyMore").onclick = () => historyPage(false).catch(error);
$("#example").onclick = () => {
  $("#prompt").value = (editing ? instructions : examples)[sampleIndex++ % 3];
  $("#prompt").focus();
  saveDraft();
};
$$("[data-idea]").forEach(b => b.onclick = () => {mode(false); $("#prompt").value = examples[b.dataset.idea];saveDraft();});
$$("[data-close]").forEach(b => b.onclick = () => b.closest("dialog").close());
$$("[data-tab]").forEach(b => b.onclick = () => selectTab(b.dataset.tab));
$$(".picks button").forEach(b => b.onclick = () => {
  pick("#" + b.parentElement.id, Number(b.value));update();saveDraft();
});
document.addEventListener("keydown",event => {
  if ($("#presets").open || $("#settings").open || $("#painter").open || $("#historyDialog").open ||
      $("#assetDialog").open) return;
  if ($("#viewer").open) {
    if (event.target === $("#tagInput")) return;
    if (event.key === "ArrowLeft") move(-1);
    if (event.key === "ArrowRight") move(1);
  } else if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    $("#composer").requestSubmit();
  } else if (event.key === "Escape" && selecting && !bulkBusy) {
    setSelecting(false);
  }
});
$("#selectMode").onclick = () => setSelecting(!selecting);
$("#bulkAll").onclick = () => {for (const item of items()) selected.add(item.id); syncSelection();};
$("#bulkNone").onclick = () => {selected.clear(); lastPicked = null; syncSelection();};
$("#bulkDelete").onclick = () => bulkDelete();
$("#bulkStar").onclick = () => {
  const chosen = items().filter(i => selected.has(i.id));
  return star(chosen, !chosen.every(i => i.starred));
};
$("#bulkTagInput").onkeydown = event => {
  if (event.key !== "Enter" && event.key !== ",") return;
  event.preventDefault();
  const name = $("#bulkTagInput").value.trim().toLowerCase().replace(/\s+/g," ");
  if (!name) return;
  $("#bulkTagInput").value = "";
  bulkTag([name], []);
};

async function upload(files) {
  try {
    if (!library || !files.length) return;
    if (editing && files.length !== 1) throw Error("Choose one reference image at a time.");
    $("#drop").disabled = true;
    let pic;
    for (const file of files) pic = await uploadOne(file);
    if (editing) mode(true,pic);
    else {tab = "images"; starredOnly = false;}
    await refresh();
    toast(editing ? "Reference saved in Inputs." : "Added "+plural(files.length,"image")+".");
  } catch (reason) {await refresh().catch(() => {}); error(reason);}
  finally {$("#drop").disabled = false;$("#file").value = "";}
}
async function uploadOne(file) {
    const ext = "."+file.name.split(".").pop().toLowerCase();
    const mime = {".png":"image/png",".jpg":"image/jpeg",".jpeg":"image/jpeg",".webp":"image/webp"}[ext];
    if (!mime || file.size > 48*1024*1024) throw Error(file.name+": choose a PNG, JPEG or WebP up to 48 MiB.");
    return request("upload?ext="+ext,file,mime);
}
$("#drop").onclick = () => $("#file").click();
$("#file").onchange = () => upload($("#file").files);
document.addEventListener("dragover",event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  document.body.classList.toggle("dragging",true);
});
document.addEventListener("dragleave",event => {
  if (!event.relatedTarget) document.body.classList.toggle("dragging",false);
});
document.addEventListener("drop",event => {
  event.preventDefault();
  document.body.classList.toggle("dragging",false);
  if (!document.querySelector("dialog[open]")) upload(event.dataTransfer.files);
});

// Brush opacity is the selection. The server applies the requested feather once.
const canvas = $("#brush");
let ctx, undo, lastPoint, erasing, previousMask;
function eraser(on) {
  erasing = on;
  press($("#erase"),on);
}
function checkpoint() {
  if (undo.length >= 12) undo.shift();
  undo.push(ctx.getImageData(0,0,canvas.width,canvas.height));
  $("#undo").disabled = false;
}
$("#paint").onclick = async () => {
  const size = SIZE;
  const base = $("#base");
  base.src = "/image/"+source.id;
  try {
    await base.decode();
    if (base.naturalWidth !== size || base.naturalHeight !== size)
      throw Error("Painting needs a "+SIZE+" × "+SIZE+" image.");
    canvas.width = canvas.height = size;
    ctx = canvas.getContext("2d",{willReadFrequently:true});
    undo = [];
    eraser(false);
    if (!mask) $("#feather").value = 4;
    if (mask && previousMask?.key === mask) {
      ctx.putImageData(previousMask.data,0,0);
      $("#feather").value = previousMask.feather;
    } else if (mask) {
      const saved = new Image();
      saved.src = "/mask/"+mask;
      await saved.decode();
      ctx.drawImage(saved,0,0);
      const data = ctx.getImageData(0,0,size,size);
      for (let i=0;i<data.data.length;i+=4) data.data.set([245,90,25,data.data[i]],i);
      ctx.putImageData(data,0,0);
      $("#feather").value = 0;
    }
    $("#undo").disabled = true;
    $("#maskError").hidden = true;
    $("#painter").showModal();
  } catch (reason) {error(reason);}
};
function draw(event) {
  const box = canvas.getBoundingClientRect();
  const x = (event.clientX-box.left)*canvas.width/box.width;
  const y = (event.clientY-box.top)*canvas.height/box.height;
  ctx.globalCompositeOperation = erasing ? "destination-out" : "source-over";
  ctx.lineWidth = Number($("#radius").value);
  ctx.strokeStyle = "#f55a19";
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(...(lastPoint || [x-0.01,y]));
  ctx.lineTo(x,y);
  ctx.stroke();
  lastPoint = [x,y];
}
canvas.onpointerdown = event => {
  if (!event.isPrimary) return;
  canvas.setPointerCapture(event.pointerId);
  checkpoint();
  lastPoint = null;
  draw(event);
};
canvas.onpointermove = event => {if (lastPoint && canvas.hasPointerCapture(event.pointerId)) draw(event);};
canvas.onlostpointercapture = () => {lastPoint = null;};
$("#erase").onclick = () => eraser(!erasing);
$("#undo").onclick = () => {
  if (undo.length) ctx.putImageData(undo.pop(),0,0);
  $("#undo").disabled = !undo.length;
};
$("#resetMask").onclick = () => {checkpoint();ctx.clearRect(0,0,canvas.width,canvas.height);};
$("#removeMask").onclick = () => {mask=null;$("#painter").close();saveDraft();update();};
$("#painter").onclose = () => {undo=[];};
$("#applyMask").onclick = async () => {
  try {
    const feather = Number($("#feather").value);
    if (!Number.isInteger(feather) || feather<0 || feather>32) throw Error("Use 0–32 pixels for feather.");
    $("#applyMask").disabled = true;
    const out = document.createElement("canvas");
    out.width = out.height = canvas.width;
    const c = out.getContext("2d");
    const data = ctx.getImageData(0,0,out.width,out.height);
    const pixels = c.createImageData(out.width,out.height);
    for (let i=0;i<pixels.data.length;i+=4) {
      pixels.data[i+3] = 255;
      pixels.data[i] = pixels.data[i+1] = pixels.data[i+2] = data.data[i+3];
    }
    c.putImageData(pixels,0,0);
    const blob = await new Promise(resolve => out.toBlob(resolve,"image/png"));
    const saved = await request("upload?ext=.png&feather="+feather,blob,"image/png");
    if (!$("#painter").open) return;
    mask = saved.mask;
    previousMask = {key:mask,data,feather};
    $("#painter").close();
    saveDraft();
    update();
  } catch (reason) {
    $("#maskError").textContent = reason.message;
    $("#maskError").hidden = false;
  } finally {$("#applyMask").disabled = false;}
};
// Presets keep the current
// subject, reference, seed and instruction, even when switching models.
function applyControls(data) {
  if (!["klein-q4","klein-q5"].includes(data.model) || !Object.hasOwn(profiles,data.profile))
    throw Error("Unsupported configuration.");
  $("#model").value = data.model;
  $("#profile").value = data.profile;
  setCount(data.count);
  for (const id of numbers) $("#"+id).value = data[id] ?? (id==="chunk_size"?"0":"");
  for (const id of switches) $("#"+id).checked = !!data[id];
  if ($("#cache").disabled) $("#cache").checked = false;
  update();
  saveDraft();
}
function storePresets(next) {
  localStorage.setItem(draftKey+".presets",JSON.stringify(next));
  presets = next;
}
function presetError(reason) {
  $("#presetError").textContent = reason.message;
  $("#presetError").hidden = false;
}
function usePreset(p) {
  applyControls(p.options);
  activePreset = p;
  saveDraft();
  update();
  $("#presets").close();
  toast("Applied "+p.name);
}
function openPresets() {
  if (!draftKey) return;
  const settings = activePreset || library.settings;
  $("#presetError").hidden = true;
  $("#presetName").value = "";
  $("#presetSystem").value = settings.system;
  $("#presetEdits").checked = settings.apply_edits;
  $("#presetList").replaceChildren(...presets.map(p=>{
    const row = document.createElement("div"), name = document.createElement("span");
    const detail = document.createElement("small");
    row.className = "line";
    name.textContent = p.name;
    detail.textContent = [p.options.model,p.options.count+" images",p.options.profile,
      p.options.low_ram && "Low RAM",p.system && "System prompt"].filter(Boolean).join(" · ");
    name.append(detail);
    const apply = document.createElement("button"), remove = document.createElement("button");
    apply.className = remove.className = "link";
    apply.textContent = "Apply";
    apply.onclick = () => {try {usePreset(p);} catch(reason){presetError(reason);}};
    remove.textContent = "Delete";
    remove.onclick = () => {
      if (!window.confirm("Delete preset “"+p.name+"”?")) return;
      try {
        storePresets(presets.filter(item=>item!==p));
        if (p===activePreset) $("#clearPreset").onclick();
        openPresets();
      } catch(reason){presetError(reason);}
    };
    row.append(name,apply,remove);
    return row;
  }));
  if (!$("#presets").open) $("#presets").showModal();
}
$("#presetsOpen").onclick = openPresets;
$("#clearPreset").onclick = () => {activePreset=null;saveDraft();update();};
$("#presetForm").onsubmit = event => {
  event.preventDefault();
  try {
    const name = $("#presetName").value.trim();
    if (!name) throw Error("Give your preset a name.");
    const p = {name,system:$("#presetSystem").value.trim(),apply_edits:$("#presetEdits").checked,
      options:{...options(),size:SIZE,count:count(),model:$("#model").value}};
    if (presets.some(item=>item.name === name) && !window.confirm("Replace preset “"+name+"”?")) return;
    storePresets([p,...presets.filter(item=>item.name!==name)]);
    usePreset(p);
  } catch(reason){presetError(reason);}
};

async function monitor() {
  if (!document.hidden) {
    let memory = {};
    try {
      memory = await request("memory");
      if (!running) cacheInfo(memory.engine);
    } catch {}
    for (const [id,label] of [["gpu","GPU"],["ram","RAM"]]) {
      const meter = $("#"+id+"Meter"), used = memory[id+"_used"], total = memory[id+"_total"];
      $("#"+id+"Value").textContent = label+" · "+(total ?
        (used/1024).toFixed(1)+" / "+(total/1024).toFixed(1)+" GiB" : "unavailable");
      meter.hidden = !total;
      if (total) {
        meter.max=total; meter.low=total*.78; meter.high=total*.92; meter.optimum=0; meter.value=used;
      }
    }
  }
  setTimeout(monitor, running ? 3000 : 8000);
}

// assets.js is a later deferred script. Start once both are ready.
document.addEventListener("DOMContentLoaded", () => {
  monitor();
  update();
  refresh().catch(error);
});

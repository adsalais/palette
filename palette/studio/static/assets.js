"use strict";
// Finished 3D assets and unfinished builds. Shares $, request, toast, icon and gallery state with app.js.

const stageNames = {encode:"Generating shapes", octree:"Extracting octrees", texture:"Painting textures"};
let assets = {assets:[], builds:[], ready:{}}, assetRequest = 0, viewing = null;

const assetUrl = (asset, file) => "/asset/"+encodeURIComponent(asset.id)+"/"+encodeURIComponent(file.path)+"?v="+file.version;
const fileSize = n => n > 1e6 ? (n/1e6).toFixed(1)+" MB" : Math.max(1,Math.round(n/1e3))+" KB";
const plural = (n, word) => n+" "+word+(n === 1 ? "" : "s");
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

async function loadAssets() {
  const id = ++assetRequest;
  const data = await request("assets");
  if (id !== assetRequest) return;
  assets = data;
  if (tab === "assets") renderAssets();
}
function buildRow(build) {
  const row = element("section", "build"), busy = ["queued","running"].includes(build.state);
  const labels = {partial:"Incomplete", error:"Failed", cancelled:"Cancelled", stopped:"Interrupted", queued:"Queued", running:"Building"};
  const names = element("span", "names", build.items.join(", ") || build.id);
  names.title = build.items.join("\n");
  row.append(element("span", "state "+build.state, labels[build.state] || build.state), names);
  if (build.log) {
    const log = element("a", "link", "Log");
    log.href = "/build/"+build.id;
    log.target = "_blank";
    row.append(log);
  }
  if (!busy) {
    const discard = element("button", "link danger", "Discard");
    discard.title = "Delete the intermediate files. The source images stay.";
    discard.onclick = () => discardBuild(build);
    row.append(discard);
    if (build.options) {
      const again = element("button", "secondary", "Continue");
      again.title = "Keep finished stages and run the remaining ones";
      again.onclick = () => submitAssets({batch:build.id});
      row.append(again);
    }
  }
  if (build.message) row.append(element("p", "notice", build.message));
  return row;
}
function assetCard(asset) {
  const card = element("div", "card"), preview = element("button", "preview"), image = element("img");
  const picture = asset.preview || asset.image;
  image.loading = "lazy";
  image.alt = asset.id;
  if (picture) image.src = assetUrl(asset, picture);
  preview.append(image);
  preview.title = "View "+asset.id;
  preview.onclick = () => openAsset(asset);
  const tags = element("div", "tags"), line = element("div", "line"), remove = element("button", "delete");
  showTags(tags, asset.tags);
  const view = element("button");
  view.append(icon("cube"), "View");
  view.onclick = preview.onclick;
  remove.title = "Move to trash";
  remove.setAttribute("aria-label", remove.title);
  remove.append(icon("trash"));
  remove.onclick = () => deleteAsset(asset);
  line.append(view, remove);
  const caption = element("div", "caption");
  caption.append(element("span", "", asset.id));
  card.append(caption, preview, tags, line);
  return card;
}
function renderAssets() {
  const box = $("#assets");
  box.hidden = tab !== "assets";
  if (box.hidden) return;
  const shown = assets.assets.filter(a => !tagFilter || a.tags.includes(tagFilter));
  const grid = element("div", "assetGrid");
  grid.append(...shown.map(assetCard));
  box.replaceChildren(...assets.builds.map(buildRow), grid);
  $("#empty").hidden = !!(shown.length || assets.builds.length);
}
async function deleteAsset(asset) {
  if (!confirm("Move "+asset.id+" and its files to the trash? You can restore it from your file manager's trash.")) return;
  if ($("#assetDialog").open) $("#assetDialog").close();
  try {
    await request("assets/delete", {id:asset.id});
    await refresh();
    toast("Moved "+asset.id+" to the trash.");
  } catch (reason) {error(reason);}
}
async function discardBuild(build) {
  if (!confirm("Delete the unfinished work on "+plural(build.items.length, "image")+"? The source images stay.")) return;
  try {
    await request("assets/discard", {id:build.id});
    await refresh();
  } catch (reason) {error(reason);}
}
function assetTags(asset) {
  showTags($("#assetTags"), asset.tags, name => saveAssetTags(asset, asset.tags.filter(t => t !== name)));
}
async function saveAssetTags(asset, tags) {
  try {
    asset.tags = (await request("assets/tags", {id:asset.id, tags})).tags;
    if (viewing === asset) assetTags(asset);
    await refresh();
  } catch (reason) {$("#assetStats").textContent = reason.message || String(reason);}
}
$("#assetTagInput").onkeydown = event => {
  if (event.key !== "Enter" && event.key !== ",") return;
  event.preventDefault();
  const name = $("#assetTagInput").value.trim().toLowerCase().replace(/\s+/g," ");
  if (!name || !viewing) return;
  $("#assetTagInput").value = "";
  if (!viewing.tags.includes(name)) saveAssetTags(viewing, [...viewing.tags, name]);
};
$("#assetDelete").onclick = () => deleteAsset(viewing);
$("#assetRename").onclick = async () => {
  const asset = viewing, name = prompt("New name for this asset, its folder and its files:", asset.id)?.trim();
  if (!name || name === asset.id) return;
  try {
    const renamed = await request("assets/rename", {id:asset.id, name});
    await refresh();
    if (viewing === asset) await openAsset(renamed);
    toast("Renamed to "+renamed.id+".");
  } catch (reason) {$("#assetStats").textContent = reason.message || String(reason);}
};
let submitting = false;
async function submitAssets(payload) {
  if (submitting) return false;
  submitting = true;
  const status = await request("assets", {...payload, enqueue:true}).catch(reason => {error(reason); return null;});
  submitting = false;
  if (!status) return false;
  if (status.state === "queued") {jobs(status); toast("3D build added to the queue.");}
  else watch(status);
  setSelecting(false);
  await selectTab("assets");
  return true;
}

// Building starts right away with the options saved in Settings.
function buildImages(pictures) {
  const again = pictures.filter(p => p.asset).length;
  if (again && !confirm((pictures.length === 1 ? "This image already has a 3D asset." : again+" of these images already have a 3D asset.")+
      " Build again? The old asset moves to the trash.")) return;
  if ($("#viewer").open) $("#viewer").close();
  return submitAssets({ids:pictures.map(p => p.id)});
}
$("#meshOpen").onclick = () => submitAssets({starred:true});
$("#bulkMesh").onclick = () => buildImages(items().filter(i => selected.has(i.id)));

function meshSettings() {
  return {model:$("#meshModel").value, quant:$("#meshQuant").value, steps:Number($("#meshSteps").value),
    seed:Number($("#meshSeed").value), remove_background:$("#meshBackground").checked,
    texture:$("#meshTexture").checked, max_faces:Number($("#meshFaces").value), ply:$("#meshPly").checked};
}
function updateMeshSettings() {
  $("#meshTextureOptions").hidden = !$("#meshTexture").checked;
  $("#meshFaces").disabled = !$("#meshTexture").checked;
  $("#meshQuant").disabled = $("#meshModel").value === "mini";
}
function showMeshSettings(o) {
  $("#meshModel").value = o.model;
  $("#meshQuant").value = o.quant;
  $("#meshSteps").value = o.steps;
  $("#meshSeed").value = o.seed;
  $("#meshBackground").checked = o.remove_background;
  $("#meshTexture").checked = o.texture;
  $("#meshFaces").value = o.max_faces;
  $("#meshPly").checked = o.ply;
  updateMeshSettings();
}
$("#meshTexture").onchange = $("#meshModel").onchange = updateMeshSettings;
// A closed section would hide the message of an invalid field.
$("#meshMore").addEventListener("invalid", () => {$("#meshMore").open = true;}, true);

// Viewer. The library is about 1 MB, so load it on first use.
function showVersion(version) {
  $$("#assetVersions button").forEach(b => press(b, b.textContent === version.label));
  const stage = $("#assetStage");
  $("#assetClips").hidden = true;
  if (version.file?.path.endsWith(".glb")) {
    const model = document.createElement("model-viewer");
    model.setAttribute("camera-controls", "");
    model.setAttribute("shadow-intensity", "0.6");
    model.setAttribute("interaction-prompt", "none");
    model.setAttribute("alt", viewing.id);
    model.src = assetUrl(viewing, version.file);
    model.addEventListener("error", () => {$("#assetStats").textContent = "This model could not be displayed. Download it instead.";});
    model.addEventListener("load", () => showClips(model));
    stage.replaceChildren(model);
  } else {
    const image = element("img");
    image.src = assetUrl(viewing, version.file);
    image.alt = version.label;
    stage.replaceChildren(image);
  }
  $("#assetStats").textContent = version.note;
}
// One button per clip of an animated model. The first one plays at once.
function showClips(model) {
  const names = model.availableAnimations;
  if (!model.isConnected || !names.length) return;
  const play = name => {
    model.animationName = name;
    model.play();
    $$("#assetClips button").forEach(b => press(b, b.textContent === name));
  };
  $("#assetClips").replaceChildren(...names.map(name => {
    const button = element("button", "", name);
    button.type = "button";
    button.onclick = () => play(name);
    return button;
  }));
  $("#assetClips").hidden = false;
  play(names[0]);
}
async function openAsset(asset) {
  try {await import("/model-viewer.min.js");} catch (reason) {return error(reason);}
  viewing = asset;
  const versions = [];
  const triangles = n => n ? n.toLocaleString()+" triangles" : "";
  if (asset.textured) versions.push({label:"Textured", file:asset.textured, note:triangles(asset.textured.triangles)});
  if (asset.image) versions.push({label:"Cut-out", file:asset.image, note:"What the 3D models saw. If parts are missing, use a plainer background and build again."});
  $("#assetTitle").textContent = asset.id;
  $("#assetVersions").replaceChildren(...versions.map(version => {
    const button = element("button", "", version.label);
    button.type = "button";
    button.onclick = () => showVersion(version);
    return button;
  }));
  const files = [[asset.textured,"Textured GLB"],[asset.octree,"Octree"],[asset.image,"Cut-out"],[asset.ply,"Full mesh PLY"]];
  $("#assetFiles").replaceChildren(...files.filter(([file]) => file).map(([file,label]) => {
    const link = element("a", "secondary");
    link.href = assetUrl(asset, file);
    link.download = file.path;
    link.append(icon("download"), label+" · "+fileSize(file.size));
    return link;
  }));
  $("#assetTagInput").value = "";
  assetTags(asset);
  if (!$("#assetDialog").open) $("#assetDialog").showModal();
  if (versions.length) showVersion(versions[0]);
}
$("#assetDialog").onclose = () => {$("#assetStage").replaceChildren(); viewing = null;};

import { generateSpectrogram } from "/shared/local-spectrogram.mjs";

const byId = (id) => document.getElementById(id);
const audio = byId("clip-audio");
const spectrogram = byId("spectrogram");
const mediaStatus = byId("media-status");
const saveStatus = byId("save-status");
const speciesFilter = byId("suggestion-species");
const kind = byId("kind");
const progress = byId("progress");
const previous = byId("previous");
const next = byId("next");
const additional = byId("additional-species");
const additionalButtons = byId("additional-buttons");
const nameForm = byId("expert-name-form");
const nameInput = byId("expert-name");
const saveReviewButton = byId("save-review");
const confirmPresent = byId("confirm-present");
let queue;
let expertName;
let position = 0;
let currentWindow;
let mediaGeneration = 0;
let saving = false;

function updateClipStatus(clip) {
    const reviewed = clip.saved.size > 0;
    clip.statusBadge.textContent = reviewed ? "Reviewed" : "Pending";
    clip.statusBadge.classList.toggle("reviewed", reviewed);
}

function showClipOverview() {
    const rows = document.createDocumentFragment();
    for (const clip of queue.clips) {
        const row = document.createElement("tr");
        clip.overviewButton = document.createElement("button");
        clip.overviewButton.type = "button";
        clip.overviewButton.className = "clip-overview-link";
        clip.overviewButton.textContent = clip.window_id;
        row.insertCell().append(clip.overviewButton);
        row.addEventListener("click", () => openOverviewClip(clip));
        clip.statusBadge = document.createElement("span");
        clip.statusBadge.className = "expert-status";
        row.insertCell().append(clip.statusBadge);
        updateClipStatus(clip);
        rows.append(row);
    }
    byId("clip-overview-rows").append(rows);
    byId("clip-overview").hidden = !queue.clips.length;
}

function matchesSuggestion(item) {
    return (!speciesFilter.value || item.species_id === speciesFilter.value) &&
        (!kind.value || item.kind === kind.value);
}

function visibleClips() {
    return queue.clips.filter((clip) => clip.suggestions.some((item) =>
        matchesSuggestion(item) &&
        (progress.value === "all" || !item.decision)));
}

function openOverviewClip(clip) {
    if (saving) return;
    let index = visibleClips().indexOf(clip);
    if (index < 0) {
        speciesFilter.value = "";
        kind.value = "";
        progress.value = "all";
        index = visibleClips().indexOf(clip);
    }
    position = index;
    saveStatus.textContent = "";
    render();
    const title = byId("clip-title");
    title.focus({ preventScroll: true });
    byId("clip-workspace").scrollIntoView({ block: "start" });
}

async function showMedia(clip) {
    if (currentWindow === clip?.window_id) return;
    currentWindow = clip?.window_id;
    const generation = ++mediaGeneration;
    const current = () => generation === mediaGeneration;
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    audio.hidden = !clip?.audio_url;
    spectrogram.replaceChildren();
    mediaStatus.textContent = "";
    if (!clip) return;
    if (!clip.audio_url) {
        mediaStatus.textContent = "Local audio is unavailable. This clip can be skipped.";
        return;
    }
    audio.src = clip.audio_url;
    mediaStatus.textContent = "Generating spectrogram…";
    try {
        const url = await generateSpectrogram(
            { audioUrl: clip.audio_url, recordingId: clip.window_id },
            (message) => { if (current()) mediaStatus.textContent = message; },
            async () => current(),
        );
        if (!current()) return;
        const image = document.createElement("img");
        image.alt = "Clip spectrogram, 0–12 kHz";
        image.src = url;
        await image.decode();
        if (!current()) return;
        spectrogram.replaceChildren(image);
        mediaStatus.textContent = "";
    } catch {
        if (current()) mediaStatus.textContent = "Spectrogram unavailable. Try audio playback.";
    }
}

function suggestionCard(clip, item) {
    const container = document.createElement("article");
    container.className = "expert-suggestion";
    const heading = document.createElement("h3");
    heading.textContent = item.species_id;
    const evidence = document.createElement("p");
    const reason = item.kind === "check_unassessed" ? "Possible additional species" :
        `Possible incorrect ${item.saved_label === "absent" ? "absence" : "presence"}`;
    evidence.textContent = `${reason} · Model presence score ${(100 * item.presence_score).toFixed(1)}%`;
    const answers = document.createElement("div");
    answers.className = "expert-answers";
    answers.setAttribute("role", "group");
    answers.setAttribute("aria-label", `Decision for ${item.species_id}`);
    for (const response of ["present", "absent", "unsure"]) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = response[0].toUpperCase() + response.slice(1);
        const answer = clip.drafts.get(item.species_id) ?? item.decision;
        button.setAttribute("aria-pressed", String(answer === response));
        button.disabled = saving;
        button.addEventListener("click", () => setDraft(clip, item.species_id, response));
        answers.append(button);
    }
    container.append(heading, evidence, answers);
    return container;
}

function renderAdditional(clip, visibleSuggestions) {
    if (additional.dataset.windowId !== clip.window_id) {
        additional.dataset.windowId = clip.window_id;
        additional.open = false;
    }
    const suggested = new Set(visibleSuggestions.map((item) => item.species_id));
    const remaining = queue.species_ids.filter((species) => !suggested.has(species));
    additional.hidden = !remaining.length;
    const prefilled = remaining.filter((species) => clip.present_species.includes(species) &&
        !clip.drafts.has(species) && !clip.saved.has(species));
    confirmPresent.hidden = !prefilled.length;
    confirmPresent.disabled = saving;
    confirmPresent.onclick = () => {
        for (const species of prefilled) clip.drafts.set(species, "present");
        clip.submission = null;
        render();
    };
    additionalButtons.replaceChildren(...remaining.map((species) => {
        const prior = prefilled.includes(species);
        const answer = clip.drafts.get(species) ?? clip.saved.get(species) ?? (prior ? "present" : "");
        const button = document.createElement("button");
        button.type = "button";
        button.value = species;
        button.textContent = answer === "unsure" ? `${species} · Unsure` : species;
        button.dataset.response = answer;
        button.setAttribute("aria-label", `${species}: ${prior ? "previously present" : answer || "unanswered"}`);
        button.disabled = saving;
        button.addEventListener("click", () => {
            const response = { present: "absent", absent: "unsure" }[answer] ?? "present";
            setDraft(clip, species, response);
            [...additionalButtons.children].find((entry) => entry.value === species)?.focus();
        });
        return button;
    }));
}

function render() {
    const clips = visibleClips();
    position = Math.max(0, Math.min(position, clips.length - 1));
    const clip = clips[position];
    const suggestions = queue.clips.flatMap((entry) => entry.suggestions);
    const decided = suggestions.filter((item) => item.decision).length;
    byId("queue-status").textContent = `${decided} of ${suggestions.length} suggestions saved for ${expertName}`;
    byId("clip-workspace").hidden = !clip;
    byId("empty").hidden = Boolean(clip);
    byId("empty").textContent = "No clips match these filters.";
    kind.disabled = saving;
    speciesFilter.disabled = saving;
    progress.disabled = saving;
    byId("clip-overview-rows").querySelector('[aria-current="true"]')?.removeAttribute("aria-current");
    clip?.overviewButton.setAttribute("aria-current", "true");
    void showMedia(clip);
    if (!clip) return;
    byId("window-id").textContent = clip.window_id;
    byId("clip-reviewed").hidden = !clip.saved.size;
    byId("present-species").textContent = `Previously marked present: ${clip.present_species.join(", ") || "None"}`;
    const cards = clip.suggestions.filter(matchesSuggestion);
    byId("suggestions").replaceChildren(...cards.map((item) => suggestionCard(clip, item)));
    renderAdditional(clip, cards);
    saveReviewButton.disabled = saving || !clip.drafts.size;
    byId("clip-position").textContent = `Clip ${position + 1} of ${clips.length}`;
    previous.disabled = saving || position === 0;
    next.disabled = saving || position === clips.length - 1;
}

function setDraft(clip, species, response) {
    if (clip.drafts.get(species) === response) return;
    clip.drafts.set(species, response);
    clip.submission = null;
    saveStatus.textContent = "Draft ready to save.";
    render();
}

function submissionId() {
    return Array.from(crypto.getRandomValues(new Uint8Array(16)),
        (value) => value.toString(16).padStart(2, "0")).join("");
}

async function saveReview() {
    const clip = visibleClips()[position];
    if (saving || !clip?.drafts.size) return;
    clip.submission ??= submissionId();
    saving = true;
    saveStatus.textContent = "Saving review…";
    render();
    try {
        const result = await fetch("/api/expert/decision", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                report_id: queue.report_id,
                window_id: clip.window_id,
                expert_name: expertName,
                submission_id: clip.submission,
                answers: Object.fromEntries(clip.drafts),
            }),
        });
        if (!result.ok) throw new Error("Save failed");
        const { saved } = await result.json();
        for (const item of clip.suggestions) {
            if (clip.drafts.has(item.species_id)) item.decision = clip.drafts.get(item.species_id);
        }
        for (const [species, answer] of clip.drafts) clip.saved.set(species, answer);
        updateClipStatus(clip);
        clip.drafts.clear();
        clip.submission = null;
        const index = visibleClips().indexOf(clip);
        if (index >= 0) position = index;
        saveStatus.textContent = `Saved ${saved} expert ${saved === 1 ? "answer" : "answers"}.`;
    } catch {
        saveStatus.textContent = "Could not save the review. Try again.";
    } finally {
        saving = false;
        render();
    }
}

async function start(event) {
    event.preventDefault();
    if (expertName) return;
    expertName = nameInput.value.trim();
    if (!expertName) {
        byId("queue-status").textContent = "Enter your expert name to start reviewing.";
        return;
    }
    nameInput.value = expertName;
    nameInput.readOnly = true;
    const startButton = nameForm.querySelector("button");
    startButton.disabled = true;
    byId("queue-status").textContent = "Loading suggestions…";
    try {
        const result = await fetch("/api/expert", {
            headers: { "X-Expert-Name": encodeURIComponent(expertName) },
        });
        if (!result.ok) throw new Error("Queue unavailable");
        queue = await result.json();
    } catch {
        expertName = "";
        nameInput.readOnly = false;
        startButton.disabled = false;
        byId("queue-status").textContent = "Could not load the expert queue. Try again.";
        return;
    }
    if (!queue.report_id) {
        byId("queue-status").textContent = "Run the expert-suggestions command, then reload this page.";
        return;
    }
    for (const clip of queue.clips) {
        clip.drafts = new Map();
        clip.saved = new Map(Object.entries(clip.saved_answers));
        for (const item of clip.suggestions) {
            item.decision = clip.saved.get(item.species_id);
        }
    }
    const speciesIds = new Set(queue.clips.flatMap((clip) =>
        clip.suggestions.map((item) => item.species_id)));
    for (const species of [...speciesIds].sort()) {
        speciesFilter.add(new Option(species, species));
    }
    byId("queue-controls").hidden = false;
    showClipOverview();
    saveReviewButton.addEventListener("click", saveReview);
    for (const control of [speciesFilter, kind, progress]) {
        control.addEventListener("change", () => {
            position = 0;
            saveStatus.textContent = "";
            render();
        });
    }
    previous.addEventListener("click", () => { position--; render(); });
    next.addEventListener("click", () => { position++; render(); });
    render();
}

nameForm.addEventListener("submit", start);

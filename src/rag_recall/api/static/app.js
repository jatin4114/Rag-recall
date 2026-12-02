"use strict";

const $ = (id) => document.getElementById(id);
const newSession = () => crypto.randomUUID();
let session = newSession();

$("key").value = sessionStorage.getItem("key") || "";
$("key").addEventListener("change", () => {
  sessionStorage.setItem("key", $("key").value);
  loadDocuments();
});

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function call(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if ($("key").value) headers["X-API-Key"] = $("key").value;
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`);
  }
  return response;
}

async function loadDocuments() {
  const list = $("documents");
  try {
    const documents = await (await call("/v1/documents")).json();
    list.replaceChildren(...documents.map((doc) => {
      const item = element("li", "", `${doc.source} (${doc.chunks})`);
      const remove = element("button", "", "×");
      remove.title = "Remove from index";
      remove.addEventListener("click", async () => {
        if (!confirm(`Remove ${doc.source} from the index?`)) return;
        const path = doc.source.split("/").map(encodeURIComponent).join("/");
        await call(`/v1/documents/${path}`, { method: "DELETE" });
        loadDocuments();
      });
      item.append(remove);
      return item;
    }));
    if (!documents.length) list.append(element("li", "", "Nothing indexed yet."));
  } catch (error) {
    list.replaceChildren(element("li", "error", error.message));
  }
}

$("file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  try {
    await call("/v1/documents", { method: "POST", body: data });
  } catch (error) {
    alert(error.message);
  }
  event.target.value = "";
  loadDocuments();
});

$("new-chat").addEventListener("click", () => {
  session = newSession();
  $("log").replaceChildren(element("p", "hint", "New conversation."));
});

function renderSources(container, sources) {
  container.replaceChildren(...sources.map((source) => {
    const details = element("details");
    details.dataset.number = source.number;
    const where = [source.title, source.heading].filter(Boolean).join(" > ");
    details.append(element("summary", "", `[${source.number}] ${where}`), element("p", "", source.text));
    return details;
  }));
}

async function ask(question) {
  const answer = element("div", "answer", "");
  const sources = element("div");
  const meta = element("div", "meta", "Searching…");
  $("log").append(element("p", "question", question), answer, sources, meta);

  const handle = (event) => {
    if (event.type === "sources") {
      renderSources(sources, event.sources);
      meta.textContent = "Writing…";
    } else if (event.type === "token") {
      answer.textContent += event.text;
    } else if (event.type === "error") {
      meta.className = "meta error";
      meta.textContent = event.detail;
    } else if (event.type === "done") {
      const result = event.answer;
      for (const details of sources.children) {
        details.classList.toggle("cited", result.cited.includes(Number(details.dataset.number)));
      }
      const notes = [`${Math.round(result.timings_ms.total)} ms`];
      if (result.abstained) notes.push("no supported answer");
      else notes.push(`${Math.round(result.groundedness * 100)}% grounded`);
      if (result.cached) notes.push("cached");
      if (result.standalone_question !== result.question) {
        notes.push(`searched: ${result.standalone_question}`);
      }
      meta.textContent = notes.join(" · ");
    }
    $("log").scrollTop = $("log").scrollHeight;
  };

  try {
    const response = await call("/v1/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: session }),
    });
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      frames.filter((f) => f.startsWith("data: ")).forEach((f) => handle(JSON.parse(f.slice(6))));
    }
  } catch (error) {
    handle({ type: "error", detail: error.message });
  }
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  $("question").value = "";
  $("send").disabled = true;
  await ask(question);
  $("send").disabled = false;
});

loadDocuments();

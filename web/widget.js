/* Embeddable chat widget.
 * Usage on any website:
 *   <script src="https://YOUR-SERVER/static/widget.js" data-api="https://YOUR-SERVER" data-title="Ask Acme"></script>
 */
(function () {
  const script = document.currentScript;
  const API = (script && script.dataset.api) || "";
  const TITLE = (script && script.dataset.title) || "Ask us anything";
  const COLOR = (script && script.dataset.color) || "#4f46e5";

  const css = `
  .rdc-btn{position:fixed;right:22px;bottom:22px;width:60px;height:60px;border-radius:50%;background:${COLOR};color:#fff;border:0;
    font-size:26px;cursor:pointer;box-shadow:0 10px 30px rgba(0,0,0,.25);z-index:2147483000}
  .rdc-box{position:fixed;right:22px;bottom:96px;width:370px;max-width:calc(100vw - 32px);height:540px;max-height:calc(100vh - 120px);
    background:#fff;border-radius:16px;box-shadow:0 20px 60px rgba(0,0,0,.25);display:none;flex-direction:column;overflow:hidden;
    font-family:Inter,system-ui,-apple-system,Segoe UI,Arial,sans-serif;z-index:2147483000}
  .rdc-box.open{display:flex}
  .rdc-head{background:${COLOR};color:#fff;padding:16px 18px;font-weight:700;font-size:16px}
  .rdc-head small{display:block;font-weight:400;opacity:.85;font-size:12px;margin-top:2px}
  .rdc-msgs{flex:1;overflow-y:auto;padding:16px;background:#f7f7fb;display:flex;flex-direction:column;gap:10px}
  .rdc-m{max-width:85%;padding:10px 13px;border-radius:14px;font-size:14px;line-height:1.45;white-space:pre-wrap}
  .rdc-u{align-self:flex-end;background:${COLOR};color:#fff;border-bottom-right-radius:4px}
  .rdc-a{align-self:flex-start;background:#fff;color:#1f2937;border:1px solid #e5e7eb;border-bottom-left-radius:4px}
  .rdc-src{font-size:11px;color:#6b7280;margin-top:6px}
  .rdc-form{display:flex;border-top:1px solid #e5e7eb}
  .rdc-form input{flex:1;border:0;padding:14px;font-size:14px;outline:none}
  .rdc-form button{border:0;background:none;color:${COLOR};font-weight:700;padding:0 16px;cursor:pointer}
  .rdc-typing{opacity:.6;font-style:italic}`;
  const style = document.createElement("style");
  style.textContent = css;
  document.head.appendChild(style);

  const btn = document.createElement("button");
  btn.className = "rdc-btn";
  btn.setAttribute("aria-label", "Open chat");
  btn.textContent = "💬";
  const box = document.createElement("div");
  box.className = "rdc-box";
  box.innerHTML = `<div class="rdc-head">${TITLE}<small>Answers from our docs · usually instant</small></div>
    <div class="rdc-msgs"></div>
    <form class="rdc-form"><input placeholder="Type your question…" maxlength="1000" required><button>Send</button></form>`;
  document.body.append(btn, box);

  const msgs = box.querySelector(".rdc-msgs");
  const form = box.querySelector("form");
  const input = form.querySelector("input");

  function add(text, who, sources) {
    const el = document.createElement("div");
    el.className = "rdc-m " + (who === "u" ? "rdc-u" : "rdc-a");
    el.textContent = text;
    if (sources && sources.length) {
      const s = document.createElement("div");
      s.className = "rdc-src";
      s.textContent = "Sources: " + [...new Set(sources.map((x) => x.doc))].join(", ");
      el.appendChild(s);
    }
    msgs.appendChild(el);
    msgs.scrollTop = msgs.scrollHeight;
    return el;
  }

  btn.onclick = () => {
    box.classList.toggle("open");
    if (box.classList.contains("open") && !msgs.children.length) add("Hi! 👋 Ask me anything about our product, pricing or policies.", "a");
    input.focus();
  };

  form.onsubmit = async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    add(q, "u");
    const typing = add("Thinking…", "a");
    typing.classList.add("rdc-typing");
    try {
      const r = await fetch(API + "/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
      const data = await r.json();
      typing.remove();
      add(data.answer || "Sorry, something went wrong.", "a", data.sources);
    } catch {
      typing.remove();
      add("Sorry, I can't connect right now. Please try again.", "a");
    }
  };
})();

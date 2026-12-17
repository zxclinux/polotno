const form = document.querySelector("form[data-chat]");
const thread = document.querySelector("[data-thread]");
const problem = document.querySelector("#chat-problem");
const drawer = document.querySelector("[data-drawer]");
const historyList = document.querySelector("[data-history]");

const UNAVAILABLE = "Куратор зараз не відповів, спробуй ще раз.";
const INVALID = "Повідомлення має бути від 1 до 1000 символів.";
const NOT_FOUND = "Цю розмову не знайдено. Почни новий чат.";

if (drawer && window.matchMedia("(max-width: 900px)").matches) drawer.open = false;

const scrollDown = () => {
  thread.scrollTop = thread.scrollHeight;
};
scrollDown();

const confirmDelete = (deleteForm) => {
  deleteForm.addEventListener("submit", (event) => {
    if (!window.confirm("Видалити цей чат?")) event.preventDefault();
  });
};
document.querySelectorAll("form[data-delete]").forEach(confirmDelete);

const paragraphs = (text) =>
  text
    .split("\n\n")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => {
      const p = document.createElement("p");
      part.split("\n").forEach((line, n) => {
        if (n) p.append(document.createElement("br"));
        p.append(line);
      });
      return p;
    });

const artref = (work) => {
  const link = document.createElement("a");
  link.className = "artref";
  link.href = `/artworks/${work.id}`;
  const thumb = document.querySelector("[data-image-base]");
  if (work.image_n !== null && thumb) {
    const img = document.createElement("img");
    img.src = `${thumb.dataset.imageBase}/thumb/${work.image_n}.webp`;
    img.alt = "";
    img.loading = "lazy";
    link.append(img);
  } else {
    const placeholder = document.createElement("span");
    placeholder.className = "artref-ph";
    placeholder.setAttribute("aria-hidden", "true");
    link.append(placeholder);
  }
  const text = document.createElement("span");
  text.className = "artref-text";
  const title = document.createElement("b");
  title.textContent = work.title;
  const meta = document.createElement("small");
  meta.textContent = [work.artist, work.year, work.style].filter(Boolean).join(" · ");
  text.append(title, meta);
  link.append(text);
  return link;
};

const bubble = (role, text, { works = [], suggestTests = false, thinking = false } = {}) => {
  const message = document.createElement("div");
  message.className = `msg ${role === "user" ? "me" : "bot"}${thinking ? " thinking" : ""}`;
  const avatar = document.createElement("div");
  avatar.className = "av";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? form.dataset.initials : "П";
  const body = document.createElement("div");
  body.className = "bubble";
  const who = document.createElement("span");
  who.className = "visually-hidden";
  who.textContent = role === "user" ? "Ти:" : "Куратор:";
  body.append(who, ...paragraphs(text), ...works.map(artref));
  if (suggestTests) {
    const tests = document.createElement("a");
    tests.className = "chat-tests";
    tests.href = "/tests";
    tests.textContent = "Перейти до тестів";
    body.append(tests);
  }
  message.append(avatar, body);
  return message;
};

const showProblem = (text) => {
  problem.textContent = text;
  problem.hidden = !text;
};

const remember = ({ id, title }) => {
  const url = `/chat/${id}`;
  const isNew = !form.dataset.conversation;
  form.dataset.conversation = String(id);
  form.action = url;
  if (isNew) {
    window.history.replaceState(null, "", url);
    document.title = `${title} · Чат · Polotno`;
    const heading = document.createElement("h1");
    heading.className = "chat-title";
    heading.textContent = title;
    thread.before(heading);
  }
  let item = historyList.querySelector(`a[data-conversation-id="${id}"]`)?.closest("li");
  if (!item) {
    item = document.querySelector("template[data-history-item]").content.firstElementChild.cloneNode(true);
    const link = item.querySelector("a");
    link.href = url;
    link.dataset.conversationId = String(id);
    link.textContent = title;
    const deleteForm = item.querySelector("form");
    deleteForm.action = `${url}/delete`;
    deleteForm.querySelector("button").setAttribute("aria-label", `Видалити чат «${title}»`);
    confirmDelete(deleteForm);
  }
  historyList.querySelectorAll("a[aria-current]").forEach((link) => link.removeAttribute("aria-current"));
  item.querySelector("a").setAttribute("aria-current", "page");
  historyList.prepend(item);
  document.querySelector(".chat-none")?.setAttribute("hidden", "");
};

if (form) {
  const input = form.querySelector("textarea");
  const button = form.querySelector("button[type=submit]");
  let busy = false;

  const fit = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight + 2}px`;
  };

  const send = async (text) => {
    const message = text.trim();
    if (busy) return;
    if (!message || message.length > 1000) {
      showProblem(INVALID);
      return;
    }
    busy = true;
    input.disabled = button.disabled = true;
    button.setAttribute("aria-busy", "true");
    showProblem("");
    input.value = "";
    fit();
    document.querySelector(".chat-hello")?.remove();
    document.querySelector("form[data-suggest]")?.remove();
    thread.append(bubble("user", message));
    const waiting = bubble("assistant", "Куратор думає…", { thinking: true });
    thread.append(waiting);
    scrollDown();
    const conversationId = form.dataset.conversation ? Number(form.dataset.conversation) : null;
    let refill = true;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, conversation_id: conversationId }),
      });
      const body = await response.json().catch(() => ({}));
      if (response.ok) {
        refill = false;
        waiting.replaceWith(
          bubble("assistant", body.reply.text, {
            works: body.reply.artworks,
            suggestTests: body.reply.suggest_tests,
          }),
        );
        remember(body.conversation);
      } else if (response.status === 503 && body.conversation_id) {
        refill = false;
        waiting.remove();
        remember({ id: body.conversation_id, title: message.slice(0, 60) });
        showProblem(UNAVAILABLE);
      } else {
        waiting.remove();
        thread.lastElementChild?.remove();
        if (response.status === 404) showProblem(NOT_FOUND);
        else if (response.status === 422) showProblem(INVALID);
        else showProblem(typeof body.detail === "string" ? body.detail : UNAVAILABLE);
      }
    } catch {
      waiting.remove();
      thread.lastElementChild?.remove();
      showProblem(UNAVAILABLE);
    } finally {
      if (refill) input.value = message;
      busy = false;
      input.disabled = button.disabled = false;
      button.removeAttribute("aria-busy");
      fit();
      scrollDown();
      input.focus();
    }
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    send(input.value);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send(input.value);
    }
  });
  input.addEventListener("input", fit);
  document.querySelector("form[data-suggest]")?.addEventListener("submit", (event) => {
    event.preventDefault();
    if (event.submitter) send(event.submitter.value);
  });
  fit();
}

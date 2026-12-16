const ask = document.querySelector("[data-generate]");
if (ask) {
  ask.addEventListener("submit", (event) => {
    const button = ask.querySelector("button");
    if (button.disabled) {
      event.preventDefault();
      return;
    }
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.querySelector("span").textContent = "Агент складає тест…";
  });
}

const quiz = document.querySelector("form[data-quiz]");
if (quiz) {
  const questions = [...quiz.querySelectorAll(".q")];
  const next = quiz.querySelector("[data-next]");
  const progress = document.querySelector(".play-progress");
  const answers = [];
  let current = 0;

  const show = (index) => {
    questions.forEach((q, n) => {
      q.hidden = n !== index;
    });
    progress.querySelector("[data-progress-text]").textContent = `Питання ${index + 1} з ${questions.length}`;
    progress.querySelector("[data-progress-bar]").style.width = `${(index / questions.length) * 100}%`;
    next.hidden = true;
    questions[index].querySelector("button.opt")?.focus();
  };

  const summary = async () => {
    const response = await fetch(`/api/quizzes/${quiz.dataset.quiz}/result`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answers }),
    });
    if (!response.ok) {
      location.reload();
      return;
    }
    const { score, total } = await response.json();
    const box = document.createElement("div");
    box.className = "summary";
    box.setAttribute("role", "status");
    const head = document.createElement("p");
    head.className = "summary-score";
    head.textContent = `${score} з ${total}`;
    const list = document.createElement("ol");
    list.className = "summary-list";
    questions.forEach((q, n) => {
      const item = document.createElement("li");
      item.className = answers[n] === Number(q.dataset.correct) ? "ok" : "miss";
      const prompt = document.createElement("span");
      prompt.textContent = q.querySelector(".q-prompt").lastChild.textContent.trim();
      const link = document.createElement("a");
      link.href = q.dataset.link;
      link.textContent = q.querySelectorAll(".opt-label")[Number(q.dataset.correct)].textContent;
      item.append(prompt, link);
      list.append(item);
    });
    const actions = document.createElement("div");
    actions.className = "d-actions";
    for (const [href, label, kind] of [[location.pathname, "Пройти ще раз", "btn-primary"], ["/tests", "До тестів", "btn-outline"]]) {
      const a = document.createElement("a");
      a.className = `btn ${kind}`;
      a.href = href;
      a.textContent = label;
      actions.append(a);
    }
    box.append(head, list, actions);
    progress.remove();
    quiz.replaceWith(box);
    head.setAttribute("tabindex", "-1");
    head.focus();
  };

  for (const label of quiz.querySelectorAll("label.opt")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "opt";
    button.dataset.value = label.querySelector("input").value;
    button.append(...[...label.childNodes].filter((node) => node.nodeName !== "INPUT"));
    label.replaceWith(button);
  }

  quiz.addEventListener("click", (event) => {
    const option = event.target.closest("button.opt");
    const q = questions[current];
    if (!option || !q.contains(option) || q.dataset.answered) return;
    q.dataset.answered = "true";
    const chosen = Number(option.dataset.value);
    const correct = Number(q.dataset.correct);
    answers[current] = chosen;
    const options = q.querySelectorAll(".opt");
    options[correct].classList.add("is-correct");
    if (chosen !== correct) options[chosen].classList.add("is-wrong");
    option.setAttribute("aria-pressed", "true");
    for (const button of options) button.disabled = true;
    const right = options[correct].querySelector(".opt-label").textContent;
    q.querySelector(".q-verdict").textContent = chosen === correct ? "Правильно" : `Неправильно. Правильна відповідь: ${right}`;
    next.textContent = current === questions.length - 1 ? "Показати результат" : "Далі";
    next.hidden = false;
    next.focus();
  });

  next.addEventListener("click", () => {
    if (current === questions.length - 1) {
      summary();
      return;
    }
    current += 1;
    show(current);
  });

  quiz.querySelector("[data-finish]").hidden = true;
  progress.hidden = false;
  show(0);
}

const form = document.querySelector(".ob");
const steps = [...form.querySelectorAll(".ob-step")];
const dots = [...form.querySelectorAll(".steps .dot")];
const back = form.querySelector("[data-back]");
const next = form.querySelector("[data-next]");
const done = form.querySelector("[data-done]");
let current = 0;

function show(index) {
  current = index;
  steps.forEach((step, i) => (step.hidden = i !== index));
  dots.forEach((dot, i) => dot.classList.toggle("on", i <= index));
  back.hidden = index === 0;
  next.hidden = index === steps.length - 1;
  done.hidden = index !== steps.length - 1;
  steps[index].querySelector("legend").focus({ preventScroll: true });
  window.scrollTo({ top: 0 });
}

form.querySelector(".steps").hidden = false;
steps.forEach((step) => step.querySelector("legend").setAttribute("tabindex", "-1"));
back.addEventListener("click", () => show(current - 1));
next.addEventListener("click", () => show(current + 1));
show(0);

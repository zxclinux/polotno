const disclosures = [...document.querySelectorAll("details.dd, details.acct-menu")];
for (const disclosure of disclosures) {
  disclosure.addEventListener("toggle", () => {
    if (!disclosure.open) return;
    for (const other of disclosures) if (other !== disclosure) other.open = false;
  });
}
document.addEventListener("click", (event) => {
  for (const disclosure of disclosures) {
    if (disclosure.open && !disclosure.contains(event.target)) disclosure.open = false;
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const disclosure of disclosures) {
    if (disclosure.open) {
      disclosure.open = false;
      disclosure.querySelector("summary").focus();
    }
  }
});

const header = document.querySelector(".nav");
const lift = () => header.classList.toggle("scrolled", window.scrollY > 8);
window.addEventListener("scroll", lift, { passive: true });
lift();

// Shared by every page with the header.

// Anything that unfolds (filter and sort lists, the account menu) closes on a click
// anywhere else or on Escape, and only one stays open at a time.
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

// The header lifts off the page once content scrolls under it.
const header = document.querySelector(".nav");
const lift = () => header.classList.toggle("scrolled", window.scrollY > 8);
window.addEventListener("scroll", lift, { passive: true });
lift();

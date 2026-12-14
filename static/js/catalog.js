import { bindReactions } from "./reactions.js";


// Filter lists: one open at a time; Escape or a click outside closes it.
const dropdowns = [...document.querySelectorAll(".dd")];
for (const dropdown of dropdowns) {
  dropdown.addEventListener("toggle", () => {
    if (!dropdown.open) return;
    for (const other of dropdowns) if (other !== dropdown) other.open = false;
  });
}
document.addEventListener("click", (event) => {
  for (const dropdown of dropdowns) if (!dropdown.contains(event.target)) dropdown.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const dropdown of dropdowns) {
    if (dropdown.open) {
      dropdown.open = false;
      dropdown.querySelector("summary").focus();
    }
  }
});

bindReactions();

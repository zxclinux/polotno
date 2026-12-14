import { bindReactions } from "./reactions.js";

const sort = document.querySelector('.toolbar select[name="sort"]');
sort?.addEventListener("change", () => sort.form.requestSubmit());

bindReactions();

import { masonry } from "./masonry.js";
import { bindReactions } from "./reactions.js";

bindReactions();
for (const grid of document.querySelectorAll(".grid")) masonry(grid);

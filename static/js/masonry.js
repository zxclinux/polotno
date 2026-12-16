const ROW = 4;

export function masonry(grid) {
  const place = (item) => {
    const height = item.getBoundingClientRect().height + parseFloat(getComputedStyle(item).marginBottom);
    item.style.gridRowEnd = `span ${Math.ceil(height / ROW)}`;
  };
  grid.classList.add("masonry");
  const observer = new ResizeObserver((entries) => {
    for (const entry of entries) place(entry.target);
  });
  const observe = (items) => {
    for (const item of items) observer.observe(item);
  };
  observe(grid.children);
  return observe;
}

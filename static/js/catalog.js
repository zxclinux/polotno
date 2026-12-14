const sort = document.querySelector('.toolbar select[name="sort"]');
sort?.addEventListener("change", () => sort.form.requestSubmit());

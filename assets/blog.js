/* Progressive enhancement only: all content and navigation work without JavaScript. */
(() => {
  if (!("IntersectionObserver" in window)) return;
  const sections = [...document.querySelectorAll(".article-section")];
  const links = [...document.querySelectorAll(".toc-list a")];
  const activate = (id) => {
    links.forEach((link) => {
      if (link.getAttribute("href") === `#${id}`) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  };
  if (sections.length) activate(sections[0].id);
  const observer = new IntersectionObserver((entries) => {
    const visible = entries.filter((entry) => entry.isIntersecting);
    if (visible.length) activate(visible[0].target.id);
  }, { rootMargin: "-10% 0px -70% 0px", threshold: 0 });
  sections.forEach((section) => observer.observe(section));
  document.querySelectorAll(".mobile-toc a").forEach((link) => {
    link.addEventListener("click", () => {
      const details = link.closest("details");
      if (details) details.open = false;
    });
  });
})();

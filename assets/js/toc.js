(() => {
  const toc = document.querySelector('nav.toc');
  if (!toc) return;

  const title = toc.querySelector('.nav__title');
  const menu = toc.querySelector('.toc__menu');
  if (!title || !menu) return;

  const details = document.createElement('details');
  details.className = toc.className;
  if (toc.id) details.id = toc.id;

  const summary = document.createElement('summary');
  summary.className = title.className;
  summary.innerHTML = title.innerHTML;

  const navigation = document.createElement('nav');
  navigation.setAttribute('aria-label', toc.getAttribute('aria-label') || 'Table of contents');
  navigation.appendChild(menu);
  navigation.addEventListener('click', (event) => {
    if (event.target.closest('a')) details.open = false;
  });

  details.append(summary, navigation);
  toc.replaceWith(details);
})();

const bar = document.querySelector('#progressBar');

function updateReadingProgress() {
  const scrollable = document.documentElement.scrollHeight - window.innerHeight;
  const progress = scrollable > 0 ? (window.scrollY / scrollable) * 100 : 0;
  bar.style.width = `${Math.min(progress, 100)}%`;
}

window.addEventListener('scroll', updateReadingProgress, { passive: true });
updateReadingProgress();

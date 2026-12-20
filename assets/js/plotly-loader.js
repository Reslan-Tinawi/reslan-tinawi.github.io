(() => {
  const PLOTLY_URL = 'https://cdn.plot.ly/plotly-2.35.3.min.js';
  const charts = Array.isArray(window.plotlyCharts) ? window.plotlyCharts : [];

  if (!charts.length) return;

  const titleCanvas = document.createElement('canvas');
  const titleContext = titleCanvas.getContext('2d');
  const titleMeasure = document.createElement('span');

  const wrapTitle = (text, maxWidth, fontSize, fontFamily) => {
    if (!titleContext) return text;
    titleContext.font = `${fontSize}px ${fontFamily}`;
    const measure = (value) => {
      titleMeasure.innerHTML = value;
      return titleContext.measureText(titleMeasure.textContent || '').width;
    };
    const lines = [];

    for (const paragraph of String(text).split(/<br\s*\/?>/gi)) {
      const words = paragraph.trim().split(/\s+/).filter(Boolean);
      let line = '';
      for (const word of words) {
        const candidate = line ? `${line} ${word}` : word;
        if (line && measure(candidate) > maxWidth) {
          lines.push(line);
          line = word;
        } else {
          line = candidate;
        }
      }
      if (line) lines.push(line);
    }

    return lines.join('<br>');
  };

  window.reslanPlotlyRender = (id, data, layout, config) => {
    const responsiveLayout = Object.assign({}, layout, { autosize: true });
    delete responsiveLayout.width;

    const element = document.getElementById(id);
    const title = typeof responsiveLayout.title === 'string'
      ? { text: responsiveLayout.title }
      : Object.assign({}, responsiveLayout.title);

    if (element && title.text) {
      const baseFont = responsiveLayout.font || {};
      const titleFont = title.font || {};
      const fontSize = Number(titleFont.size || (baseFont.size ? baseFont.size * 1.4 : 17)) || 17;
      const fontFamily = titleFont.family || baseFont.family || 'Arial, sans-serif';
      const maxWidth = Math.max(100, element.clientWidth - 32);
      const wrappedText = wrapTitle(title.text, maxWidth, fontSize, fontFamily);

      if (wrappedText !== title.text || element.clientWidth < 700) {
        const lineCount = wrappedText.split(/<br\s*\/?>/gi).length;
        const topPadding = 16;
        const baseline = topPadding + fontSize;
        const titleHeight = lineCount * fontSize * 1.3;
        const existingMargin = responsiveLayout.margin || {};
        const existingMarginTop = Number(existingMargin.t) || 0;
        const containerHeight = element.clientHeight || Number(responsiveLayout.height) || 600;

        // Plotly automargin can place multiline titles above the SVG.
        // Reserve space explicitly and position the first baseline inside it.
        title.text = wrappedText;
        title.automargin = false;
        title.x = 0.5;
        title.xanchor = 'center';
        title.xref = 'container';
        title.y = 1 - (baseline / containerHeight);
        title.yref = 'container';
        title.yanchor = 'top';
        responsiveLayout.title = title;
        responsiveLayout.margin = Object.assign({}, existingMargin, {
          t: Math.max(100, existingMarginTop, topPadding + titleHeight + 12)
        });
      }
    }

    return window.Plotly.newPlot(
      id,
      data,
      responsiveLayout,
      Object.assign({}, config, { responsive: true })
    );
  };

  let plotlyPromise;
  let renderQueue = Promise.resolve();

  const loadPlotly = () => {
    if (window.Plotly) return Promise.resolve(window.Plotly);

    if (!plotlyPromise) {
      plotlyPromise = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = PLOTLY_URL;
        script.async = true;
        script.onload = () => resolve(window.Plotly);
        script.onerror = () => {
          plotlyPromise = undefined;
          reject(new Error(`Failed to load Plotly from ${PLOTLY_URL}`));
        };
        document.head.appendChild(script);
      });
    }

    return plotlyPromise;
  };

  const renderChart = async (chart) => {
    const element = document.getElementById(chart.id);
    if (!element || chart.rendered || chart.rendering) return;

    chart.rendering = true;
    element.setAttribute('data-plotly-state', 'loading');

    try {
      await loadPlotly();
      await chart.render();
      chart.rendered = true;
      element.setAttribute('data-plotly-state', 'rendered');
    } catch (error) {
      chart.rendering = false;
      element.setAttribute('data-plotly-state', 'error');
      console.error(`Plotly chart ${chart.id} failed to render`, error);
    }
  };

  const requestChart = (chart) => {
    if (chart.requested || chart.rendered) return;
    chart.requested = true;
    renderQueue = renderQueue.then(() => renderChart(chart));
  };

  if (!('IntersectionObserver' in window)) {
    charts.forEach(requestChart);
    return;
  }

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;

      const chart = charts.find((item) => item.id === entry.target.id);
      if (!chart) continue;

      observer.unobserve(entry.target);
      requestChart(chart);
    }
  }, { rootMargin: '600px 0px', threshold: 0.01 });

  for (const chart of charts) {
    const element = document.getElementById(chart.id);
    if (!element) continue;

    element.setAttribute('data-plotly-state', 'pending');
    observer.observe(element);
  }

  window.addEventListener('beforeprint', () => charts.forEach(requestChart), { once: true });
})();

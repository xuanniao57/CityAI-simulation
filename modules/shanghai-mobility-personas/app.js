const payload = window.SHANGHAI_MOBILITY_PERSONAS;

const activityColors = {
  rest: '#27313f',
  home: '#60a5fa',
  commute: '#f59e0b',
  work: '#34d399',
  mobile_work: '#fb7185',
  study: '#22d3ee',
  dining: '#fbbf24',
  leisure: '#c084fc',
  care: '#a3e635',
  errands: '#f97316',
};

const state = {
  selectedId: payload.personas[0].id,
  censusGender: 'all',
  censusSearch: '',
  selectedCensusCellId: null,
};

const elements = {
  summaryStrip: document.querySelector('#summaryStrip'),
  personaCount: document.querySelector('#personaCount'),
  personaList: document.querySelector('#personaList'),
  selectedSegment: document.querySelector('#selectedSegment'),
  selectedTitle: document.querySelector('#selectedTitle'),
  selectedRhythm: document.querySelector('#selectedRhythm'),
  selectedShare: document.querySelector('#selectedShare'),
  demographics: document.querySelector('#demographics'),
  valueTags: document.querySelector('#valueTags'),
  radarChart: document.querySelector('#radarChart'),
  activityLegend: document.querySelector('#activityLegend'),
  rhythmChart: document.querySelector('#rhythmChart'),
  activityBars: document.querySelector('#activityBars'),
  sampleChart: document.querySelector('#sampleChart'),
  promptText: document.querySelector('#promptText'),
  copyPrompt: document.querySelector('#copyPrompt'),
  evidenceList: document.querySelector('#evidenceList'),
  censusPanel: document.querySelector('#censusPanel'),
  censusSummaryText: document.querySelector('#censusSummaryText'),
  censusSearch: document.querySelector('#censusSearch'),
  censusGenderFilter: document.querySelector('#censusGenderFilter'),
  censusTable: document.querySelector('#censusTable'),
  censusDetail: document.querySelector('#censusDetail'),
};

function formatCompact(value) {
  return new Intl.NumberFormat('zh-CN', { notation: 'compact', maximumFractionDigits: 1 }).format(value);
}

function formatPercent(value) {
  return `${((Number(value) || 0) * 100).toFixed(1)}%`;
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (character) => {
    const entities = {
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    };
    return entities[character];
  });
}

function censusAtlas() {
  return payload.censusOccupationAtlas || { summary: { available: false }, occupationSexCells: [], estimatedAgeCells: [] };
}

function renderSummary() {
  const staySample = payload.dataSummary.staySample;
  const population = payload.dataSummary.population;
  const censusSummary = censusAtlas().summary || {};
  const generated = new Date(payload.generatedAt).toLocaleString('zh-CN', { hour12: false });
  const items = [
    ['画像类型', `${payload.personas.length}类`],
    ['人口抽样', formatCompact(population.sampleRows)],
    ['停留抽样', formatCompact(staySample.sampledRows)],
    ['七普职业', censusSummary.available ? `${censusSummary.occupationMiddleCategoryCount}类` : '未接入'],
    ['细分单元', censusSummary.available ? `${censusSummary.estimatedOccupationSexAgeCellCount}个` : '0个'],
    ['生成时间', generated.replace(/:\d{2}$/, '')],
  ];
  elements.summaryStrip.innerHTML = items
    .map(([label, value]) => `<div class="summary-item"><span>${label}</span><strong>${value}</strong></div>`)
    .join('');
  elements.personaCount.textContent = `${payload.personas.length} profiles`;
}

function renderPersonaList() {
  elements.personaList.innerHTML = payload.personas
    .map((persona) => {
      const activeClass = persona.id === state.selectedId ? ' active' : '';
      return `
        <button class="persona-button${activeClass}" type="button" data-id="${persona.id}">
          <strong>${persona.title}</strong>
          <span>${persona.rhythmSummary}</span>
          <div class="persona-meta"><span>${persona.segment}</span><span>${persona.share}%</span></div>
        </button>
      `;
    })
    .join('');

  elements.personaList.querySelectorAll('button').forEach((button) => {
    button.addEventListener('click', () => {
      state.selectedId = button.dataset.id;
      renderAll();
    });
  });
}

function selectedPersona() {
  return payload.personas.find((persona) => persona.id === state.selectedId) || payload.personas[0];
}

function renderBasics(persona) {
  elements.selectedSegment.textContent = persona.segment;
  elements.selectedTitle.textContent = persona.title;
  elements.selectedRhythm.textContent = persona.rhythmSummary;
  elements.selectedShare.textContent = `${persona.share}%`;

  const labels = {
    gender: '性别',
    age: '年龄',
    job: '职业',
    income: '收入',
    household: '家庭/居住',
    mobilityMode: '主要方式',
  };
  elements.demographics.innerHTML = Object.entries(labels)
    .map(([key, label]) => `<div><dt>${label}</dt><dd>${persona.demographics[key]}</dd></div>`)
    .join('');

  elements.valueTags.innerHTML = persona.sharedValues.map((value) => `<span class="tag">${value}</span>`).join('');
  elements.promptText.textContent = persona.llmPrompt;
  const modelNotes = persona.modelNotes
    ? Object.entries(persona.modelNotes).map(([label, text]) => `<li><strong>${label}</strong>：${text}</li>`)
    : [];
  const evidence = persona.evidence.map((item) => `<li>${item}</li>`);
  elements.evidenceList.innerHTML = [...modelNotes, ...evidence].join('');
}

function renderLegend() {
  elements.activityLegend.innerHTML = Object.entries(payload.activityLabels)
    .map(
      ([key, label]) => `
        <span class="legend-item"><i class="swatch" style="background:${activityColors[key]}"></i>${label}</span>
      `,
    )
    .join('');
}

function renderRhythmChart(persona) {
  const chartWidth = 980;
  const chartHeight = 292;
  const padding = { top: 26, right: 18, bottom: 48, left: 36 };
  const innerWidth = chartWidth - padding.left - padding.right;
  const innerHeight = 176;
  const barGap = 4;
  const barWidth = innerWidth / 24 - barGap;

  const bars = persona.schedule
    .map((hourData, hourIndex) => {
      let yOffset = padding.top + innerHeight;
      const x = padding.left + hourIndex * (barWidth + barGap);
      const rects = Object.entries(hourData.shares)
        .filter(([, share]) => share > 0)
        .map(([activity, share]) => {
          const height = (share / 100) * innerHeight;
          yOffset -= height;
          return `<rect x="${x.toFixed(2)}" y="${yOffset.toFixed(2)}" width="${barWidth.toFixed(2)}" height="${height.toFixed(2)}" fill="${activityColors[activity]}"><title>${hourData.hour}:00 ${payload.activityLabels[activity]} ${share}%</title></rect>`;
        })
        .join('');
      const label = hourIndex % 3 === 0 ? `<text class="axis-text" x="${(x + barWidth / 2).toFixed(2)}" y="${chartHeight - 22}" text-anchor="middle">${hourIndex}</text>` : '';
      return `${rects}${label}`;
    })
    .join('');

  const mobilityLine = persona.schedule
    .map((hourData, hourIndex) => {
      const x = padding.left + hourIndex * (barWidth + barGap) + barWidth / 2;
      const y = padding.top + innerHeight + 38 - hourData.mobility * 0.48;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');

  elements.rhythmChart.innerHTML = `
    <svg class="rhythm-svg" viewBox="0 0 ${chartWidth} ${chartHeight}" role="img" aria-label="24小时时间节律堆叠图">
      <text class="chart-title" x="${padding.left}" y="17">活动占比</text>
      <line x1="${padding.left}" y1="${padding.top + innerHeight}" x2="${chartWidth - padding.right}" y2="${padding.top + innerHeight}" stroke="var(--line)" stroke-width="1" />
      ${bars}
      <polyline points="${mobilityLine}" fill="none" stroke="var(--accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
      <text class="axis-text" x="${chartWidth - padding.right}" y="${padding.top + innerHeight + 34}" text-anchor="end">绿色折线：移动强度</text>
      <text class="axis-text" x="${padding.left}" y="${chartHeight - 22}">小时</text>
    </svg>
  `;
}

function renderActivityBars(persona) {
  const totals = Object.entries(persona.activityTotals)
    .sort((left, right) => right[1] - left[1])
    .slice(0, 8);
  elements.activityBars.innerHTML = totals
    .map(([activity, hours]) => {
      const width = Math.min(100, (hours / 10) * 100);
      return `
        <div class="bar-row">
          <span class="bar-label">${payload.activityLabels[activity]}</span>
          <span class="bar-track"><span class="bar-fill" style="width:${width}%;background:${activityColors[activity]}"></span></span>
          <span class="bar-value">${hours.toFixed(1)}h</span>
        </div>
      `;
    })
    .join('');
}

function renderRadar(persona) {
  const metrics = Object.entries(persona.metrics);
  const size = 260;
  const center = size / 2;
  const radius = 88;
  const angleStep = (Math.PI * 2) / metrics.length;

  const pointFor = (index, value) => {
    const angle = -Math.PI / 2 + index * angleStep;
    const distance = (value / 100) * radius;
    return [center + Math.cos(angle) * distance, center + Math.sin(angle) * distance];
  };

  const outerPoints = metrics.map(([, value], index) => pointFor(index, 100));
  const metricPoints = metrics.map(([, value], index) => pointFor(index, value));
  const grid = [25, 50, 75, 100]
    .map((value) => {
      const points = metrics.map(([, _metric], index) => pointFor(index, value)).map((point) => point.join(',')).join(' ');
      return `<polygon points="${points}" fill="none" stroke="var(--line)" stroke-width="1" />`;
    })
    .join('');

  const axes = outerPoints
    .map(([x, y], index) => {
      const [labelX, labelY] = pointFor(index, 117);
      const label = metrics[index][0];
      return `<line x1="${center}" y1="${center}" x2="${x}" y2="${y}" stroke="var(--line)" /><text class="axis-text" x="${labelX}" y="${labelY}" text-anchor="middle" dominant-baseline="middle">${label}</text>`;
    })
    .join('');

  elements.radarChart.innerHTML = `
    <svg class="radar-svg" viewBox="0 0 ${size} ${size}" role="img" aria-label="共同价值指标雷达图">
      ${grid}
      ${axes}
      <polygon points="${metricPoints.map((point) => point.join(',')).join(' ')}" fill="rgba(45,212,191,0.2)" stroke="var(--accent)" stroke-width="3" />
      ${metricPoints.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.8" fill="var(--accent)" />`).join('')}
    </svg>
  `;
}

function normalizeSeries(values) {
  const entries = Array.from({ length: 24 }, (_, hour) => [hour, Number(values[String(hour).padStart(2, '0')] || 0)]);
  const maxValue = Math.max(...entries.map(([, value]) => value), 1);
  return entries.map(([hour, value]) => [hour, Math.round((value / maxValue) * 100)]);
}

function renderSampleChart(persona) {
  const personaCurve = persona.rhythmCalibration?.hourlyIntensity || {};
  const baselineCurve = payload.dataSummary.staySample.hourlyStarts;
  const entries = Array.from({ length: 24 }, (_, hour) => [hour, Number(personaCurve[String(hour).padStart(2, '0')] || 0)]);
  const baselineEntries = normalizeSeries(baselineCurve);
  const width = 560;
  const height = 230;
  const padding = { top: 22, right: 18, bottom: 38, left: 42 };
  const innerWidth = width - padding.left - padding.right;
  const innerHeight = height - padding.top - padding.bottom;
  const points = entries
    .map(([hour, value]) => {
      const x = padding.left + (hour / 23) * innerWidth;
      const y = padding.top + innerHeight - (value / 100) * innerHeight;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');
  const baselinePoints = baselineEntries
    .map(([hour, value]) => {
      const x = padding.left + (hour / 23) * innerWidth;
      const y = padding.top + innerHeight - (value / 100) * innerHeight;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');
  const labels = entries
    .filter(([hour]) => hour % 4 === 0)
    .map(([hour]) => {
      const x = padding.left + (hour / 23) * innerWidth;
      return `<text class="axis-text" x="${x.toFixed(2)}" y="${height - 14}" text-anchor="middle">${hour}</text>`;
    })
    .join('');
  const peakLabels = (persona.rhythmCalibration?.peakHours || [])
    .map((hour) => {
      const value = personaCurve[String(hour).padStart(2, '0')] || 0;
      const x = padding.left + (hour / 23) * innerWidth;
      const y = padding.top + innerHeight - (value / 100) * innerHeight;
      return `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="4.5" fill="var(--warn)"><title>${hour}:00 强度 ${value}</title></circle>`;
    })
    .join('');
  const sourceLabel = persona.rhythmCalibration?.source === 'matched_lbs_blended'
    ? `LBS匹配 ${formatCompact(persona.rhythmCalibration.matchedRows)} 条`
    : '画像日程校准';

  elements.sampleChart.innerHTML = `
    <svg class="sample-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="画像节律校准曲线">
      <text class="chart-title" x="${padding.left}" y="16">画像节律强度</text>
      <line x1="${padding.left}" y1="${padding.top + innerHeight}" x2="${width - padding.right}" y2="${padding.top + innerHeight}" stroke="var(--line)" />
      <polyline points="${baselinePoints}" fill="none" stroke="rgba(148,163,184,0.55)" stroke-width="2" stroke-dasharray="5 5" stroke-linecap="round" stroke-linejoin="round" />
      <polyline points="${points}" fill="none" stroke="var(--warn)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" />
      ${peakLabels}
      ${labels}
      <text class="axis-text" x="${width - padding.right}" y="36" text-anchor="end">亮线：当前画像</text>
      <text class="axis-text" x="${width - padding.right}" y="54" text-anchor="end">暗线：全城LBS基线</text>
      <text class="axis-text" x="${width - padding.right}" y="${height - 14}" text-anchor="end">${sourceLabel}</text>
      <text class="axis-text" x="${padding.left}" y="${height - 14}">小时</text>
    </svg>
  `;
}

function bindCopy(persona) {
  elements.copyPrompt.onclick = async () => {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(persona.llmPrompt);
    } else {
      const textArea = document.createElement('textarea');
      textArea.value = persona.llmPrompt;
      textArea.setAttribute('readonly', '');
      textArea.style.position = 'fixed';
      textArea.style.opacity = '0';
      document.body.appendChild(textArea);
      textArea.select();
      document.execCommand('copy');
      document.body.removeChild(textArea);
    }
    elements.copyPrompt.textContent = '已复制';
    window.setTimeout(() => {
      elements.copyPrompt.textContent = '复制提示词';
    }, 1200);
  };
}

function filteredCensusCells() {
  const atlas = censusAtlas();
  const term = state.censusSearch.trim().toLowerCase();
  return (atlas.occupationSexCells || [])
    .filter((cell) => {
      const genderMatches = state.censusGender === 'all' || cell.gender === state.censusGender;
      const haystack = `${cell.occupation} ${cell.majorGroup} ${(cell.lbsProxyJobs || []).join(' ')}`.toLowerCase();
      return genderMatches && (!term || haystack.includes(term));
    })
    .sort((left, right) => right.censusEmployed - left.censusEmployed);
}

function estimatedAgeRowsFor(cell) {
  const atlas = censusAtlas();
  return (atlas.estimatedAgeCells || [])
    .filter((row) => row.occupationCategoryId === cell.occupationCategoryId && row.gender === cell.gender)
    .sort((left, right) => right.estimatedCount - left.estimatedCount);
}

function renderCensusDetail(cell) {
  if (!cell) {
    elements.censusDetail.innerHTML = '<p class="empty-note">当前筛选没有匹配的职业中类。</p>';
    return;
  }
  const ageRows = estimatedAgeRowsFor(cell);
  const topAges = ageRows.slice(0, 8)
    .map((row) => {
      const width = Math.max(5, Math.min(100, Number(row.estimatedShareWithinOccupationSex || 0) * 100));
      return `
        <div class="age-chip">
          <span>${escapeHtml(row.age)}</span>
          <strong>${formatCompact(row.estimatedCount)}</strong>
          <i style="width:${width.toFixed(1)}%"></i>
        </div>
      `;
    })
    .join('');
  const proxyJobs = (cell.lbsProxyJobs || []).map((job) => `<span class="tag">${escapeHtml(job)}</span>`).join('');
  elements.censusDetail.innerHTML = `
    <div class="census-detail-head">
      <div>
        <p class="eyebrow">${escapeHtml(cell.majorGroup)}</p>
        <h4>${escapeHtml(cell.occupation)} / ${escapeHtml(cell.gender)}</h4>
      </div>
      <div class="mini-stats">
        <span><strong>${formatCompact(cell.censusEmployed)}</strong>官方人数</span>
        <span><strong>${formatPercent(cell.shareAmongGenderEmployed)}</strong>同性别就业占比</span>
        <span><strong>${formatPercent(cell.shareWithinOccupation)}</strong>职业内占比</span>
      </div>
    </div>
    <div class="age-grid">${topAges}</div>
    <div class="proxy-row">
      <span>LBS代理职业</span>
      <div>${proxyJobs || '<span class="tag">性别年龄总体分布</span>'}</div>
    </div>
    <p class="census-note">年龄拆分是 LBS 粗职业年龄分布估计；4-6a 只提供职业中类与性别的官方计数。</p>
  `;
}

function bindCensusControls() {
  elements.censusSearch.oninput = (event) => {
    state.censusSearch = event.target.value;
    renderCensusAtlas();
  };
  elements.censusGenderFilter.querySelectorAll('button').forEach((button) => {
    button.onclick = () => {
      state.censusGender = button.dataset.gender;
      renderCensusAtlas();
    };
  });
  elements.censusTable.querySelectorAll('button').forEach((button) => {
    button.onclick = () => {
      state.selectedCensusCellId = button.dataset.cellId;
      renderCensusAtlas();
    };
  });
}

function renderCensusAtlas() {
  const atlas = censusAtlas();
  if (!atlas.summary?.available) {
    elements.censusPanel.hidden = true;
    return;
  }
  elements.censusPanel.hidden = false;
  const summary = atlas.summary;
  const cells = filteredCensusCells();
  const selectedCell = cells.find((cell) => cell.id === state.selectedCensusCellId) || cells[0];
  state.selectedCensusCellId = selectedCell?.id || null;

  elements.censusSummaryText.textContent = `${summary.occupationMiddleCategoryCount} 个职业中类，${summary.occupationSexCellCount} 个职业-性别单元，${summary.estimatedOccupationSexAgeCellCount} 个职业-性别-年龄估计单元`;
  elements.censusSearch.value = state.censusSearch;
  elements.censusGenderFilter.querySelectorAll('button').forEach((button) => {
    button.classList.toggle('active', button.dataset.gender === state.censusGender);
  });

  const rows = cells
    .map((cell) => {
      const activeClass = cell.id === state.selectedCensusCellId ? ' active' : '';
      const ageText = (cell.topEstimatedAgeProfile || [])
        .slice(0, 3)
        .map((age) => `${age.age} ${formatPercent(age.share)}`)
        .join(' / ');
      const proxyText = (cell.lbsProxyJobs || []).slice(0, 3).join('、') || cell.ageProfileSource?.source || '总体年龄';
      return `
        <button class="census-row${activeClass}" type="button" data-cell-id="${escapeHtml(cell.id)}">
          <span class="census-main"><strong>${escapeHtml(cell.occupation)}</strong><em>${escapeHtml(cell.majorGroup)}</em></span>
          <span>${escapeHtml(cell.gender)}</span>
          <span>${formatCompact(cell.censusEmployed)}</span>
          <span>${escapeHtml(ageText)}</span>
          <span>${escapeHtml(proxyText)}</span>
        </button>
      `;
    })
    .join('');
  elements.censusTable.innerHTML = `
    <div class="census-row census-head">
      <span>职业中类</span><span>性别</span><span>官方人数</span><span>年龄估计</span><span>LBS依据</span>
    </div>
    ${rows || '<p class="empty-note">当前筛选没有匹配的职业中类。</p>'}
  `;
  renderCensusDetail(selectedCell);
  bindCensusControls();
}

function renderAll() {
  const persona = selectedPersona();
  renderPersonaList();
  renderBasics(persona);
  renderLegend();
  renderRhythmChart(persona);
  renderActivityBars(persona);
  renderRadar(persona);
  renderSampleChart(persona);
  renderCensusAtlas();
  bindCopy(persona);
}

renderSummary();
renderAll();
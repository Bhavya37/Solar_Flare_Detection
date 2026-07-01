import factoryModule from 'react-plotly.js/factory';
import Plotly from 'plotly.js-dist-min';

// Handle both ESM default and CJS module exports
const createPlotlyComponent = factoryModule.default || factoryModule;
const Plot = createPlotlyComponent(Plotly);

export default Plot;

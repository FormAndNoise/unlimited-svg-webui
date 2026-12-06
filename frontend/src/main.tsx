import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './index.css';

// No React.StrictMode on purpose: the mount effect opens the SSE job
// stream, and StrictMode's dev double-invoke would open it twice.
const rootEl = document.getElementById('root');
if (!rootEl) throw new Error('Missing #root element');

createRoot(rootEl).render(
  <React.Fragment>
    <App />
  </React.Fragment>,
);

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import './index.css'
import './App.css'
import Landing from './pages/Landing'
import App from './App.tsx'
import Login from './pages/Login'
import Signup from './pages/Signup'
import ForgotPassword from './pages/ForgotPassword'
import AuthGate from './components/AuthGate'
import Dashboard from './pages/Dashboard'
import Phrases from './pages/Phrases'
import Radar from './pages/Radar'
import Compare from './pages/Compare'
import Journal from './pages/Journal'
import { warmBackend } from './utils/apiBase'
import { refreshAuth } from './utils/auth'

warmBackend()
// Restore the session from the HTTP-only cookie before the first route renders,
// so protected pages do not bounce a signed-in user to /login.
refreshAuth()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/app" element={<AuthGate><App /></AuthGate>} />
        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route path="/forgot-password" element={<ForgotPassword />} />
        <Route path="/phrases" element={<Phrases />} />
        <Route path="/radar" element={<Radar />} />
        <Route path="/compare" element={<Compare />} />
        <Route path="/journal" element={<AuthGate><Journal /></AuthGate>} />
        <Route path="/dashboard" element={<AuthGate><Dashboard /></AuthGate>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)

import { defineConfig, devices } from '@playwright/test';

/** The built English pages with a made-up program behind them, see `e2e/fake-backend.ts`. */
export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  forbidOnly: !!process.env['CI'],
  reporter: 'list',
  use: { baseURL: 'http://127.0.0.1:4310/en/', trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    command: 'node e2e/serve.mjs',
    url: 'http://127.0.0.1:4310/en/index.html',
    reuseExistingServer: !process.env['CI'],
  },
});

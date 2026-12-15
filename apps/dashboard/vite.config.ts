/// <reference types="vitest/config" />
import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vite';

const dashboardApiTarget = process.env.VESTIGE_API_TARGET ?? 'http://127.0.0.1:3927';

const presentBackendOrigin = {
	headers: { origin: dashboardApiTarget }
};

export default defineConfig({
	plugins: [tailwindcss(), sveltekit()],
	define: {
		__VESTIGE_PUBLIC_SITE__: JSON.stringify(process.env.VESTIGE_PUBLIC_SITE === '1')
	},
	server: {
		port: 5173,
		headers: {
			'Cross-Origin-Opener-Policy': 'same-origin',
			'Cross-Origin-Embedder-Policy': 'require-corp'
		},
		proxy: {
			'/dashboard/api': {
				target: dashboardApiTarget,
				changeOrigin: true,
				...presentBackendOrigin,
				rewrite: (path) => path.replace(/^\/dashboard/, '')
			},
			'/api': {
				target: dashboardApiTarget,
				changeOrigin: true,
				...presentBackendOrigin
			},
			'/ws': {
				target: dashboardApiTarget.replace('http', 'ws'),
				ws: true,
				changeOrigin: true,
				...presentBackendOrigin
			}
		}
	},
	test: {
		include: ['src/**/*.test.ts'],
		environment: 'node',
		alias: {
			$lib: new URL('./src/lib', import.meta.url).pathname
		}
	}
});

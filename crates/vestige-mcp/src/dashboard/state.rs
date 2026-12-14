//! Dashboard shared state.

use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokio::sync::{Mutex, broadcast, watch};
use vestige_core::Storage;

use super::events::VestigeEvent;
use crate::cognitive::CognitiveEngine;
use crate::server::McpServer;

pub const EVENT_CHANNEL_CAPACITY: usize = 4096;

#[derive(Clone)]
pub struct AppState {
    pub storage: Arc<Storage>,
    pub cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    pub event_tx: broadcast::Sender<VestigeEvent>,
    pub start_time: Instant,
    stopped: Arc<watch::Sender<bool>>,
    mcp: Arc<OnceLock<Arc<McpServer>>>,
}

impl AppState {
    pub fn new(storage: Arc<Storage>, cognitive: Option<Arc<Mutex<CognitiveEngine>>>) -> Self {
        let (event_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self::with_event_tx(storage, cognitive, event_tx)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<VestigeEvent> {
        self.event_tx.subscribe()
    }

    pub fn with_event_tx(
        storage: Arc<Storage>,
        cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) -> Self {
        Self {
            storage,
            cognitive,
            event_tx,
            start_time: Instant::now(),
            stopped: Arc::new(watch::channel(false).0),
            mcp: Arc::new(OnceLock::new()),
        }
    }

    pub fn mcp_server(&self) -> Arc<McpServer> {
        self.mcp
            .get_or_init(|| {
                let cognitive = self.cognitive.clone().unwrap_or_else(|| {
                    let mut engine = CognitiveEngine::new();
                    engine.hydrate(&self.storage);
                    Arc::new(Mutex::new(engine))
                });
                Arc::new(McpServer::new_with_events(
                    Arc::clone(&self.storage),
                    cognitive,
                    self.event_tx.clone(),
                ))
            })
            .clone()
    }

    pub fn stop(&self) {
        self.stopped.send_replace(true);
    }

    pub async fn stopped(&self) {
        let mut stopped = self.stopped.subscribe();
        let _ = stopped.wait_for(|stopped| *stopped).await;
    }

    pub fn emit(&self, event: VestigeEvent) {
        let _ = self.event_tx.send(event);
    }
}

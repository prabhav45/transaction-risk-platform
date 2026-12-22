package com.riskplatform.alerts;

import static org.assertj.core.api.Assertions.assertThat;

import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.web.client.RestClient;

/**
 * Runs the whole service against a fake scoring API. Transaction ids decide
 * what the fake does: "risky-..." is flagged, "down-..." gets a 500 error,
 * anything else is a low score.
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class AlertsServiceTest {

    static final AtomicReference<String> lastScoringRequest = new AtomicReference<>();
    static final AtomicInteger scoringCalls = new AtomicInteger();
    static final HttpServer fakeScoring = startFakeScoring();

    static HttpServer startFakeScoring() {
        try {
            HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            server.createContext("/score", exchange -> {
                scoringCalls.incrementAndGet();
                String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
                lastScoringRequest.set(body);
                if (body.contains("\"down-")) {
                    exchange.sendResponseHeaders(500, -1);
                    exchange.close();
                    return;
                }
                boolean risky = body.contains("\"risky-");
                String reply = """
                        {"transaction_id": "x", "score": %s, "flagged": %s,
                         "reasons": ["payment_format=ACH (+2.85)", "is_new_receiver=1 (+1.58)"],
                         "model_version": "abc123def456"}
                        """.formatted(risky ? "0.9" : "0.001", risky);
                byte[] bytes = reply.getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().add("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, bytes.length);
                exchange.getResponseBody().write(bytes);
                exchange.close();
            });
            server.start();
            return server;
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    @DynamicPropertySource
    static void scoringUrl(DynamicPropertyRegistry registry) {
        registry.add("scoring.url", () -> "http://127.0.0.1:" + fakeScoring.getAddress().getPort());
    }

    @AfterAll
    static void stopFakeScoring() {
        fakeScoring.stop(0);
    }

    @LocalServerPort
    int port;

    @Autowired
    AlertRepository repository;

    RestClient client;

    @BeforeEach
    void setUp() {
        repository.deleteAll();
        scoringCalls.set(0);
        client = RestClient.builder()
                .baseUrl("http://localhost:" + port)
                .defaultStatusHandler(status -> true, (request, response) -> { })  // never throw
                .build();
    }

    static Map<String, Object> payment(String id) {
        Map<String, Object> p = new java.util.HashMap<>(Map.of(
                "transaction_id", id, "payment_format", "ACH", "payment_currency", "US Dollar",
                "amount_paid", 12500.0, "sent_count_1h", 0, "sent_count_24h", 0,
                "is_new_receiver", 1, "is_cross_currency", 0,
                "received_count_24h", 3, "received_unique_senders_24h", 3));
        p.put("amount_vs_avg", null);
        p.put("received_amount_vs_avg", null);
        return p;
    }

    ResponseEntity<Map<String, Object>> post(String path, Object body) {
        return client.post().uri(path).contentType(MediaType.APPLICATION_JSON).body(body)
                .retrieve().toEntity(new ParameterizedTypeReference<>() { });
    }

    ResponseEntity<Map<String, Object>> patch(String path, Object body) {
        return client.patch().uri(path).contentType(MediaType.APPLICATION_JSON).body(body)
                .retrieve().toEntity(new ParameterizedTypeReference<>() { });
    }

    List<Map<String, Object>> alerts(String query) {
        return client.get().uri("/alerts" + query).retrieve()
                .body(new ParameterizedTypeReference<>() { });
    }

    @Test
    @SuppressWarnings("unchecked")
    void flaggedPaymentCreatesOneAlertEvenIfSentTwice() {
        var first = post("/payments", payment("risky-1"));
        assertThat(first.getStatusCode().value()).isEqualTo(200);
        assertThat(first.getBody()).containsEntry("flagged", true).containsKey("alert_id");

        var second = post("/payments", payment("risky-1"));
        assertThat(second.getBody().get("alert_id")).isEqualTo(first.getBody().get("alert_id"));

        var all = alerts("");
        assertThat(all).hasSize(1);
        assertThat(all.get(0)).containsEntry("status", "OPEN").containsEntry("transaction_id", "risky-1");
        assertThat((List<Object>) all.get(0).get("reasons")).containsExactly(
                "payment_format=ACH (+2.85)", "is_new_receiver=1 (+1.58)");
    }

    @Test
    void routinePaymentCreatesNoAlert() {
        var response = post("/payments", payment("routine-1"));
        assertThat(response.getBody()).containsEntry("flagged", false).containsEntry("alert_id", null);
        assertThat(alerts("")).isEmpty();
    }

    @Test
    void sendsSnakeCaseFieldsToTheScoringApi() {
        post("/payments", payment("routine-2"));
        assertThat(lastScoringRequest.get())
                .contains("\"sent_count_1h\":0", "\"received_unique_senders_24h\":3", "\"amount_vs_avg\":null");
    }

    @Test
    void scoringOutageGives503AndNoAlert() {
        var response = post("/payments", payment("down-1"));
        assertThat(response.getStatusCode().value()).isEqualTo(503);
        assertThat(alerts("")).isEmpty();
    }

    @Test
    void invalidPaymentIsRejectedWithoutCallingScoring() {
        var bad = payment("risky-2");
        bad.put("amount_paid", -5);
        assertThat(post("/payments", bad).getStatusCode().value()).isEqualTo(400);
        assertThat(scoringCalls.get()).isZero();
    }

    @Test
    void analystReviewsAnAlert() {
        Object id = post("/payments", payment("risky-3")).getBody().get("alert_id");

        var reviewed = patch("/alerts/" + id, Map.of("status", "CONFIRMED", "note", "known mule account"));
        assertThat(reviewed.getStatusCode().value()).isEqualTo(200);
        assertThat(reviewed.getBody()).containsEntry("status", "CONFIRMED")
                .containsEntry("review_note", "known mule account");
        assertThat(reviewed.getBody().get("reviewed_at")).isNotNull();

        assertThat(alerts("?status=OPEN")).isEmpty();
        assertThat(alerts("?status=CONFIRMED")).hasSize(1);
    }

    @Test
    void badReviewsAreRejected() {
        Object id = post("/payments", payment("risky-4")).getBody().get("alert_id");
        assertThat(patch("/alerts/" + id, Map.of("status", "OPEN")).getStatusCode().value()).isEqualTo(400);
        assertThat(patch("/alerts/" + id, Map.of("status", "MAYBE")).getStatusCode().value()).isEqualTo(400);
        assertThat(patch("/alerts/999999", Map.of("status", "DISMISSED")).getStatusCode().value()).isEqualTo(404);
    }

    @Test
    void healthProbesAreUp() {
        var live = client.get().uri("/actuator/health/liveness").retrieve()
                .toEntity(new ParameterizedTypeReference<Map<String, Object>>() { });
        assertThat(live.getBody()).containsEntry("status", "UP");
    }
}

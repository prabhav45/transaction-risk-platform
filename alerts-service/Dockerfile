# Stage 1: compile with the full JDK and Maven.
FROM eclipse-temurin:21-jdk AS build
WORKDIR /src
COPY .mvn/ .mvn/
COPY mvnw pom.xml ./
# Download libraries in their own layer, reused until pom.xml changes.
RUN ./mvnw -q -B dependency:go-offline
COPY src/ src/
# Tests run in CI; the image build only packages.
RUN ./mvnw -q -B package -DskipTests

# Stage 2: only the Java runtime and the finished app.
FROM eclipse-temurin:21-jre
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /src/target/alerts-service-0.0.1-SNAPSHOT.jar app.jar
USER 10001
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]

# ☕ Project 46: Cloud-Native Coffee Tracker: Zero-to-GitOps Learning Lab - Course 1

![Fedora](https://img.shields.io/badge/OS-Fedora_Linux-51A2DA?style=for-the-badge&logo=fedora&logoColor=white) [![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/) ![Podman](https://img.shields.io/badge/Podman-Rootless-892CA0?style=for-the-badge&logo=podman&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Minikube-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white) ![Helm](https://img.shields.io/badge/Helm-Charts-0F1689?style=for-the-badge&logo=helm&logoColor=white) ![Crossplane](https://img.shields.io/badge/Crossplane-IaC-FF6B00?style=for-the-badge&logo=crossplane&logoColor=white)
![ArgoCD](https://img.shields.io/badge/ArgoCD-GitOps-EF7B4D?style=for-the-badge&logo=argo&logoColor=white) ![PostgreSQL](https://img.shields.io/badge/SQL-PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=for-the-badge&logo=prometheus&logoColor=white) ![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?style=for-the-badge&logo=grafana&logoColor=white)

> **From a single Python script to a self-healing, fully observable GitOps platform — 100% free, open-source, and running locally on your Fedora notebook.**

[![Follow-along Notebook](https://img.shields.io/badge/Follow--along-Jupyter_Notebook-F37626?logo=jupyter&logoColor=white&style=for-the-badge)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/c7cc2cd2a5662a9377662f49401e608dc279edf6/PythonContainerizationProject/Project46_CoffeeTrackerApp/Project_46_Cloud_Native_Coffee_Tracker.ipynb)

[![Discussion](https://img.shields.io/badge/Read-Notebook%20Discussion-1F6FEB?logo=markdown&logoColor=white&style=for-the-badge)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/c7cc2cd2a5662a9377662f49401e608dc279edf6/PythonContainerizationProject/Project46_CoffeeTrackerApp/Project_46_Execution_Walkthrough_Report.md)

## Contents

1. Header & Project Overview
    - Title, technology badges (Python, Podman, Kubernetes, Helm, Crossplane, ArgoCD, Prometheus, Grafana), TL;DR description of the goal, and the complete architecture diagram (Mermaid).
2. The Big Picture: The Restaurant Analogy
    - Easy-to-understand explanation of how all 10 tools (including K9s, Prometheus, and Grafana) work together, with a concise table of responsibilities.
3. Free Setup on Fedora (including K9s)
	  - Hardware recommendation (at least 8–12 GB RAM due to the monitoring stack), installation of podman, kubectl, minikube, helm, and k9s via dnf, and starting Minikube with rootless Podman.
4. The Application & the Data Model (Python, PostgreSQL & Metrics)
	  - Explanation of the project structure, the SQL table design (coffee_logs), the FastAPI endpoints, and the /metrics endpoint for Prometheus.
5. Phase 1: Containerization with Podman
    - Line-by-line explanation of the containerfile (non-root user on Fedora), local image build (podman build), and loading into Minikube (minikube image load).
6. Phase 2: Infrastructure as Code with Crossplane & PostgreSQL
    - Two-step deployment: Crossplane installs the PostgreSQL server (provider-helm), sets up the database and user (provider-sql), and automatically generates the access credentials secret. Live check with K9s.
7. Phase 3: Packaging with Helm
    - Create your own Helm charts (Chart.yaml, values.yaml, deployment.yaml, service.yaml, and servicemonitor.yaml) and link them to the Crossplane secret.
8. Phase 4: Full Automation (GitOps with ArgoCD)
    - Fork the repository, install ArgoCD, apply application.yaml, and perform the live scaling test (replicaCount: 1 → 3 via git push).
9. Phase 5: Observability & Monitoring (Prometheus & Grafana)
    - Deploy the lightweight kube-prometheus-stack via ArgoCD, open Grafana in the browser, and visualize your own coffee rating metrics.
10. Troubleshooting & Cleanup
    - Common Fedora and Kubernetes pitfalls (ImagePullBackOff, CrashLoopBackOff, RAM management) as well as how to properly stop and delete the cluster.


---

## 1. Project Profile & Executive Summary

### What You Will Build
In this hands-on, end-to-end engineering lab, you will build, containerize, deploy, automate, and monitor a complete cloud-native application from scratch. At the heart of the project is the **Coffee Tracker**, a lightweight, production-grade **Python (FastAPI)** web service designed to log, rate, and analyze specialty coffee beans, roasteries, and brewing methods. 

Rather than running this application as an isolated local script, you will transform it into a resilient distributed system. Your Python application will persist its data inside a relational **PostgreSQL** database. However, you will never manually install PostgreSQL or copy-paste database passwords into configuration files. Instead, you will leverage **Crossplane** to turn Kubernetes into a universal control plane—allowing you to declare a custom `CoffeeDatabase` resource in YAML that automatically provisions the database engine, creates isolated user credentials, and injects them securely into your application namespace as a Kubernetes `Secret`.

To package your application cleanly, you will build rootless, security-hardened container images using **Podman** on **Fedora Linux** and bundle your Kubernetes manifests into a configurable **Helm** chart. Once your infrastructure and application blueprints are stored in **GitHub**, you will hand over operational control to **ArgoCD**. Through **GitOps**, every `git push` becomes an automated deployment trigger: ArgoCD continuously reconciles your local **Minikube** cluster with your Git repository, automatically rolling out application updates, scaling replicas, and healing configuration drift. Finally, you will instrument your Python API to expose custom business metrics to **Prometheus** and visualize real-time coffee tasting analytics alongside cluster health in **Grafana**, while inspecting live workloads through the terminal UI of **K9s**.

### Why This Project Exists: Bridging the Cloud-Native Learning Gap

Learning modern DevOps and Platform Engineering presents a classic chicken-and-egg problem. Tutorials on individual tools are abundant—you can easily find a five-minute guide on writing a `Dockerfile`, a basic introduction to `kubectl`, or a standalone explanation of Helm templates. Yet in real-world engineering environments, none of these tools operate in isolation. The true complexity—and the true power—of cloud-native architecture emerges at the **integration boundaries**:

* How does a container built locally with rootless Podman seamlessly enter a local Kubernetes cluster without requiring paid external container registries?
* How does an application pod dynamically discover the host address, port, and password of a database that did not exist five minutes ago?
* How do Crossplane, Helm, and ArgoCD divide responsibilities without stepping on each other's toes or causing synchronization conflicts?
* How do you observe custom application behavior (like how many espresso shots were logged today) using the exact same monitoring pipeline that tracks CPU and memory usage?
* Most importantly: **How can an individual student, developer, or aspiring platform engineer practice this entire enterprise-grade stack on a personal laptop without spending a single cent on AWS, GCP, or Azure cloud bills?**

This repository was engineered specifically to answer those questions. By utilizing **Fedora Linux**—a distribution natively built around modern container standards (`cgroups v2`, SELinux, and rootless Podman)—combined with **Minikube**, you gain a self-contained, zero-cost sandbox capable of running the exact same architectural patterns used by large-scale platform teams.

### Learning Objectives & Core Competencies

By completing every phase of this lab, you will move beyond surface-level command memorization and develop deep, transferable intuition across seven core domains of modern infrastructure engineering:

1. **Cloud-Native Application Design (Python & PostgreSQL):**
   * Implement the Twelve-Factor App methodology by strictly separating configuration from code via environment variables.
   * Design clean RESTful endpoints (`GET`, `POST`) using FastAPI and manage relational persistence with PostgreSQL.
   * Expose application-level telemetry using Prometheus client instrumentation.
2. **Secure, Rootless Containerization (Podman):**
   * Author multi-layered `Containerfiles` optimized for minimal attack surfaces and fast build caching.
   * Run containers without root privileges on Fedora Linux, understanding how user namespaces and SELinux labels protect your host system.
   * Load local container images directly into Minikube's internal daemon.
3. **Kubernetes Fundamentals & Live Inspection (Minikube & K9s):**
   * Operate a multi-component local Kubernetes cluster configured for rootless Podman execution.
   * Understand core primitives (`Pods`, `Deployments`, `Services`, `Secrets`, `Namespaces`, `CustomResourceDefinitions`).
   * Master rapid terminal-based cluster debugging, log streaming, and resource inspection using **K9s**.
4. **Declarative Application Packaging (Helm):**
   * Transform static, repetitive Kubernetes YAML manifests into dynamic, reusable Helm templates.
   * Parameterize deployment replicas, container image tags, resource limits, and secret references using `values.yaml`.
5. **Infrastructure as Code & Platform Engineering (Crossplane):**
   * Understand how Crossplane extends the Kubernetes API to manage stateful infrastructure alongside stateless workloads.
   * Build custom infrastructure abstractions using `CompositeResourceDefinitions` (XRDs) and `Compositions`.
   * Chain Crossplane's `provider-helm` and `provider-sql` (`postgresql.sql.crossplane.io`) to provision a PostgreSQL instance, create logical databases and roles, and publish connection secrets automatically.
6. **Continuous Delivery & GitOps (ArgoCD):**
   * Transition from imperative CLI commands (`kubectl apply`, `helm install`) to declarative Git-driven operations.
   * Configure ArgoCD `Applications` to monitor your GitHub fork and synchronize both infrastructure and application states automatically.
   * Experience automated self-healing when manual changes deviate from the Git source of truth.
7. **Full-Stack Observability (Prometheus & Grafana):**
   * Deploy a resource-tuned monitoring stack (`kube-prometheus-stack`) via GitOps.
   * Configure `ServiceMonitor` resources so Prometheus automatically scrapes metrics from your Python pods.
   * Build and import Grafana dashboards that correlate infrastructure health with real-time Coffee Tracker usage.

### Complete End-to-End System Architecture

The diagram below illustrates the complete architecture you will construct across the five hands-on phases of this guide. Every arrow represents a real data flow, control loop, or dependency within your Fedora workstation:

```mermaid
flowchart TB
    %% Styling Definitions
    classDef human fill:#2d3436,stroke:#dfe6e9,stroke-width:2px,color:#ffffff
    classDef git fill:#1e272e,stroke:#ff7675,stroke-width:2px,color:#ffffff
    classDef control fill:#0984e3,stroke:#74b9ff,stroke-width:2px,color:#ffffff
    classDef workload fill:#6c5ce7,stroke:#a29bfe,stroke-width:2px,color:#ffffff
    classDef data fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#ffffff
    classDef obs fill:#e17055,stroke:#fab1a0,stroke-width:2px,color:#ffffff

    Dev(["👩‍💻 Developer on Fedora Linux<br/>(VS Code / Terminal / Podman)"]):::human
    K9s(["🖥️ K9s Terminal UI<br/>(Live Cluster Inspection)"]):::obs

    subgraph LocalBuild ["Local Workstation Layer (Podman)"]
        Img[("📦 Rootless Container Image<br/>coffee-tracker:v1")]:::workload
    end

    subgraph GitHub ["Source of Truth (GitHub)"]
        Repo[("🐙 Git Repository<br/>/app | /crossplane | /helm | /argocd")]:::git
    end

    subgraph Minikube ["Minikube Kubernetes Cluster (Rootless Podman Driver)"]
        
        subgraph GitOpsNS ["Namespace: argocd"]
            Argo["🔄 ArgoCD Controller<br/>(Continuous Reconciliation)"]:::control
        end

        subgraph CrossplaneNS ["Namespace: crossplane-system"]
            CP["⚙️ Crossplane Core<br/>(XRD & Composition Engine)"]:::control
            ProvHelm["🔌 provider-helm"]:::control
            ProvSQL["🔌 provider-sql<br/>(postgresql.sql.crossplane.io)"]:::control
        end

        subgraph AppNS ["Namespace: default (Application & Data)"]
            Claim["📜 CoffeeDatabase Claim<br/>(Declarative DB Request)"]:::control
            HelmRel["⎈ Helm Release<br/>(Deployment, Service, ServiceMonitor)"]:::control
            Secret[["🔐 K8s Secret<br/>coffee-db-secret"]]:::data
            Pod["🐍 Python FastAPI Pods<br/>(REST API + /metrics)"]:::workload
            PG[("🐘 PostgreSQL Instance<br/>(coffee_db + coffee_logs)")]:::data
        end

        subgraph MonNS ["Namespace: monitoring"]
            Prom["🔥 Prometheus Server<br/>(Scrapes /metrics)"]:::obs
            Graf["📊 Grafana UI<br/>(Dashboards & Analytics)"]:::obs
        end
    end

    %% Build & Push Flows
    Dev -->|"1. podman build &<br/>minikube image load"| Img
    Dev -->|"2. git commit & git push"| Repo
    Dev -.->|"Interactive Debugging"| K9s
    K9s -.->|"Watches Pods, Logs & CRDs"| Minikube

    %% GitOps Synchronization
    Repo <-->|"3. Polls Changes &<br/>Detects Drift"| Argo
    Argo -->|"4a. Applies /crossplane"| Claim
    Argo -->|"4b. Syncs /helm"| HelmRel
    Argo -->|"4c. Deploys Monitoring"| Prom

    %% Crossplane Provisioning Chain
    Claim -->|"Triggers"| CP
    CP --> ProvHelm
    CP --> ProvSQL
    ProvHelm -->|"5a. Deploys DB Engine"| PG
    ProvSQL -->|"5b. Creates DB, Role & Grants"| PG
    CP -.->|"5c. Writes Host, User & Password"| Secret

    %% Application Runtime
    Img -.->|"Loaded into Node"| Pod
    HelmRel -->|"Manages Replicas"| Pod
    Secret -.->|"Mounted as Env Vars"| Pod
    Pod <-->|"6. Read / Write Coffee Logs (TCP 5432)"| PG

    %% Observability Loop
    Prom -->|"7. Scrapes HTTP & Coffee Metrics"| Pod
    Graf -->|"8. Queries PromQL"| Prom
    Dev -.->|"Port-Forward (Browser UI)"| Graf
    Dev -.->|"Port-Forward (Browser UI)"| Argo
```

### Understanding the Four Control Loops in This Architecture

To appreciate how clean and modular this setup is, look closely at the four distinct automation loops shown in the diagram above:

#### 1. The Inner Development Loop (Podman $\rightarrow$ Minikube)
When you modify your Python code in `/app`, you need a fast way to test it inside Kubernetes without waiting for external CI pipelines or pushing images over the internet. Using **Podman** on Fedora, you compile your `Containerfile` into an OCI-compliant image and inject it directly into Minikube's container cache via `minikube image load`. This gives you sub-minute feedback cycles while maintaining identical runtime parity with production clusters.

#### 2. The Infrastructure Provisioning Loop (Crossplane $\rightarrow$ PostgreSQL)
Traditional Kubernetes deployments treat databases as an external afterthought—something an administrator creates manually beforehand. Here, your Git repository contains a high-level claim (`CoffeeDatabase`). **Crossplane** intercepts this claim and executes a two-stage orchestration pipeline:
* First, `provider-helm` spins up the PostgreSQL server pod and persistent storage inside Minikube.
* Second, `provider-sql` connects to that newly running PostgreSQL server using administrative credentials, creates a dedicated logical database (`coffee_db`), provisions a restricted application user, and publishes the resulting connection string into a Kubernetes `Secret` (`coffee-db-secret`).

#### 3. The Application & GitOps Reconciliation Loop (GitHub $\rightarrow$ ArgoCD $\rightarrow$ Helm)
Your Python pods require both the container image from Loop 1 and the database `Secret` generated in Loop 2. **Helm** acts as the glue, templating your Kubernetes `Deployment` so that the database credentials are automatically mapped into environment variables (`DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`). **ArgoCD** sits above both Helm and Crossplane, continuously comparing the live state of your Minikube cluster against your GitHub repository. Whether you scale your Python API from 1 to 3 replicas or update a database parameter, committing to Git triggers an automatic, auditable rollout.

#### 4. The Observability & Feedback Loop (FastAPI $\rightarrow$ Prometheus $\rightarrow$ Grafana)
Once your application is serving traffic, blind operation is no longer acceptable. Your FastAPI service exposes a `/metrics` endpoint alongside its standard business routes. **Prometheus** discovers your pods automatically via a Helm-managed `ServiceMonitor` and scrapes both technical telemetry (request latency, HTTP error rates, memory footprint) and domain metrics (total coffee logs recorded). **Grafana** transforms these time-series metrics into visual dashboards accessible directly in your Fedora browser, while **K9s** gives you instant keyboard-driven visibility into every pod, secret, and custom resource inside your terminal.

### Hardware & Environment Snapshot

Because this architecture runs a complete enterprise stack simultaneously on a single machine, resource efficiency has been carefully engineered into every manifest:

| Component | Purpose | Execution Mode | Resource Footprint |
| :--- | :--- | :--- | :--- |
| **Host OS** | Base environment & container engine | Fedora Workstation (39+) | Native (`cgroups v2` + SELinux) |
| **Minikube** | Single-node Kubernetes control plane | Rootless Podman driver | 4 vCPUs / 6–8 GB RAM allocated |
| **PostgreSQL** | Relational SQL persistence | Single-instance Pod via Crossplane | ~150–250 MB RAM |
| **Crossplane** | Infrastructure control plane & providers | Core + `provider-helm` + `provider-sql` | ~350–500 MB RAM |
| **ArgoCD** | GitOps continuous delivery engine | Standard install in `argocd` namespace | ~400–600 MB RAM |
| **Monitoring** | Metrics collection & visualization | Tuned `kube-prometheus-stack` | ~500–700 MB RAM |
| **Coffee App** | Python FastAPI REST & Metrics service | 1–3 scalable Pods via Helm | ~60–90 MB RAM per pod |
| **K9s** | Interactive cluster terminal UI | Native Fedora CLI binary | ~30 MB RAM (Host only) |

> [!NOTE]
> **Ready to explore how these pieces fit together conceptually before touching the terminal?** Proceed to **Chapter 2: The Big Picture — The Restaurant Analogy**, where we break down every single tool using an intuitive real-world mental model.

---

# 2. The Big Picture: The Restaurant Analogy

Before you write a single line of YAML, build a container image, or run a `kubectl` command, take a step back and look at the entire ecosystem as a whole. One of the biggest hurdles for newcomers to cloud-native engineering is **tool fatigue**. When you look at a stack containing **Python**, **PostgreSQL**, **Podman**, **Minikube**, **Kubernetes**, **Helm**, **Crossplane**, **ArgoCD**, **K9s**, **Prometheus**, and **Grafana**, it is natural to ask:

* *"Why do I need ten different tools just to run a small Python web application?"*
* *"Where does Kubernetes end and Crossplane begin?"*
* *"Why use both Helm and ArgoCD instead of just running a script?"*
* *"How do K9s, Prometheus, and Grafana differ if they all show me what is happening inside my cluster?"*

To answer these questions intuitively—without drowning in abstract distributed-systems jargon—let us step out of the data center and walk into a **modern, high-efficiency specialty coffee shop and restaurant**.

## 🍽️ Welcome to "Cloud-Native Roasters"

Imagine you are opening a flagship specialty coffee bar and bistro. At first, when you are just experimenting with espresso recipes in your home kitchen, you do everything yourself: you grind the beans, pull the shot, write down tasting notes on a sticky note, and hand the cup to a friend.

However, the moment you open your doors to hundreds of paying customers every day, doing everything manually breaks down. Recipes get forgotten, sticky notes get lost, espresso machines run out of water without warning, and nobody knows which roast is selling best. To scale reliably, you organize your restaurant into **specialized roles, standardized containers, automated supply chains, and real-time monitoring boards**.

Every single tool in our **Coffee Tracker** architecture corresponds directly to an essential role or system inside this restaurant.

```mermaid
flowchart TB
    %% Styling
    classDef kitchen fill:#6c5ce7,stroke:#a29bfe,stroke-width:2px,color:#ffffff
    classDef storage fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#ffffff
    classDef ops fill:#0984e3,stroke:#74b9ff,stroke-width:2px,color:#ffffff
    classDef gitops fill:#d63031,stroke:#ff7675,stroke-width:2px,color:#ffffff
    classDef obs fill:#e17055,stroke:#fab1a0,stroke-width:2px,color:#ffffff

    RecipeBook[("📖 GitHub Repository<br/>(The Master Recipe & Operations Bible)")]:::gitops
    Inspector["🕵️ ArgoCD<br/>(Quality & Franchise Inspector)"]:::gitops
    
    subgraph Restaurant ["🏢 Minikube (The Test Kitchen & Simulator)"]
        Manager["👔 Kubernetes & kubectl<br/>(The Floor & Operations Manager)"]:::ops
        Walkie["📻 K9s<br/>(Manager's Live Walkie-Talkie & CCTV)"]:::obs
        
        Blueprint["📐 Helm<br/>(Standardized Station Blueprints)"]:::ops
        Supply["🚚 Crossplane<br/>(Automated Kitchen Supply & Plumbing)"]:::ops
        
        subgraph Station ["Cooking Station (Pod)"]
            Box["📦 Podman<br/>(Vacuum-Sealed Ingredient Box)"]:::kitchen
            Chef["👨‍🍳 Python (FastAPI)<br/>(The Head Barista & Chef)"]:::kitchen
        end
        
        Fridge[("🧊 PostgreSQL<br/>(The Walk-In Pantry & Ledger)")]:::storage
        
        Meters["⏱️ Prometheus<br/>(Smart Utility & Order Counters)"]:::obs
        Board["📺 Grafana<br/>(Executive Digital Wallboard)"]:::obs
    end

    RecipeBook <-->|"1. Compares reality vs. rules"| Inspector
    Inspector -->|"2. Enforces station setup"| Blueprint
    Inspector -->|"2. Orders new appliances"| Supply
    Blueprint -->|"3. Configures station"| Manager
    Supply -->|"3. Installs & wires up"| Fridge
    Box -->|"4. Unpacks identical kitchen"| Chef
    Manager -->|"5. Supervises & restarts"| Chef
    Chef <-->|"6. Stores & reads tasting logs"| Fridge
    Walkie -.->|"Live terminal control"| Manager
    Meters -->|"7. Reads counters & sensors"| Chef
    Board -->|"8. Displays live charts"| Meters
```

---

## 🧩 Deep Dive: The 10 Roles in Detail

Let us walk through each component of the stack—grouped into four logical layers—to understand **what problem it solves**, **how it behaves in our restaurant analogy**, and **what concrete job it performs** in our Fedora Coffee Tracker lab.

### Layer 1: The Core Application & Data (Cooking & Storage)

#### 1. Python (FastAPI) — *The Head Barista & Chef*
* **The Problem It Solves:** At the core of every software product is business logic—the rules that transform user input into useful actions. Without application code, all the servers and automation tools in the world would just be an empty building with no food to serve.
* **In the Restaurant:** Python is your **Head Barista and Chef**. When a customer walks up to the counter and asks to log a new tasting note (*"Ethiopia Yirgacheffe, V60 pour-over, 5 out of 5 stars"*), the barista takes the order, validates that the ingredients make sense, prepares the response, and hands back a receipt. Similarly, when someone asks for a list of all coffees tasted this week, the chef retrieves the ingredients and plates the answer.
* **Crucial Design Detail:** A good chef does not memorize the combination lock to the walk-in freezer or hardcode supplier phone numbers onto their apron. Instead, the chef checks the whiteboard on the kitchen wall when their shift starts. In cloud-native engineering, this is called **Twelve-Factor Configuration**: our Python FastAPI code reads database addresses and passwords dynamically from environment variables injected at runtime.
* **Concrete Job in Coffee Tracker:** Runs the REST API (`GET /coffees`, `POST /coffees`, `GET /health`), validates incoming JSON payloads using Pydantic models, and exposes operational counters at `/metrics`.

#### 2. SQL & PostgreSQL — *The Walk-In Pantry & Permanent Ledger*
* **The Problem It Solves:** Chefs are great at cooking in the moment, but they have terrible long-term memory. If a chef goes home for the night or gets replaced during a shift change, everything they held in their head disappears. In computing terms, Python processes are **stateless**—when a container restarts, its in-memory variables are wiped clean.
* **In the Restaurant:** PostgreSQL is your **temperature-controlled walk-in pantry and permanent accounting ledger**. Whenever the barista finishes logging a coffee review, they immediately walk over to the pantry and write it down in a strictly structured ledger book (`coffee_logs` table) with columns for date, bean name, roastery, brew method, and rating. Even if all baristas are replaced simultaneously, the ledger remains intact, organized, and searchable. Furthermore, because PostgreSQL is a multi-user network database, three different baristas can read from and write to the ledger at the exact same time without tearing the pages.
* **Concrete Job in Coffee Tracker:** Stores all persistent coffee tasting records inside a dedicated logical database (`coffee_db`) secured with role-based credentials.

### Layer 2: Packaging & Runtime Environment (The Kitchen Infrastructure)

#### 3. Podman & Containerfile — *The Vacuum-Sealed Meal-Prep Box*
* **The Problem It Solves:** Have you ever heard a developer say, *"Well, it worked fine on my laptop!"*? A recipe cooked in a humid kitchen at sea level behaves differently than the exact same recipe cooked at high altitude with different oven brands. Software suffers from the same issue: different Python versions, missing system libraries, or conflicting Fedora packages can break an application when moved from one machine to another.
* **In the Restaurant:** Podman is your **industrial vacuum-sealing and meal-prep packaging machine**, and the `Containerfile` is the **packing checklist**. Before opening a new station, you pack the barista's exact espresso tamper, calibrated scale, Python interpreter, FastAPI libraries, and recipe code into a tamper-proof, standardized transport box (an **OCI Container Image**). Wherever that box is opened—on your Fedora laptop, a colleague's workstation, or a cloud server—the inside environment is 100% identical down to the last milligram.
* **Why Podman on Fedora?** Unlike traditional Docker daemons that require all-powerful `root` privileges (the equivalent of giving every kitchen delivery driver the master key to the building's safe), Podman runs **rootless** by default on Fedora Linux, isolating containers safely inside your regular user namespace.
* **Concrete Job in Coffee Tracker:** Builds the `coffee-tracker:v1` container image locally from `app/Containerfile` and loads it directly into Minikube's internal image cache.

#### 4. Minikube — *The Full-Scale Test Kitchen & Simulator*
* **The Problem It Solves:** Real-world production restaurants span multiple buildings, industrial generators, and dozens of specialized rooms. Buying three physical servers or renting cloud infrastructure just to practice running a restaurant would be expensive and wasteful.
* **In the Restaurant:** Minikube is your **compact, full-scale test kitchen built inside your garage**. It simulates an entire multi-room commercial restaurant inside a single isolated environment on your Fedora notebook. Every electrical outlet, plumbing pipe, and safety inspection rule works identically to a massive flagship restaurant, allowing you to practice real operations without paying a cent in rent.
* **Concrete Job in Coffee Tracker:** Creates and manages a single-node Kubernetes cluster on Fedora using the rootless Podman driver (`minikube start --driver=podman`).

#### 5. Kubernetes & `kubectl` — *The Floor & Operations Manager*
* **The Problem It Solves:** Once you have vacuum-sealed container boxes and a kitchen space, someone has to manage the daily shift. What happens if a barista faints from exhaustion (an application crash)? What happens when a tour bus arrives outside and 200 customers order espresso at once (a traffic spike)? How do customers find the service counter without walking into the back kitchen?
* **In the Restaurant:** Kubernetes is your tireless, 24/7 **Floor and Operations Manager**, and `kubectl` is the **clipboard and intercom** you use to give the manager direct instructions.
  * If a barista drops a glass and stops working (`Pod` crash), Kubernetes notices within seconds and immediately dispatches a fresh replacement barista.
  * If lunch rush hits, Kubernetes opens two additional identical service counters (`ReplicaSet` scaling) and places a friendly host at the front door (`Service`) who routes incoming guests evenly to whichever counter is free.
  * Kubernetes also holds the locked key-safe (`Secrets`) and hands the pantry key exclusively to authorized baristas.
* **Concrete Job in Coffee Tracker:** Schedules and runs our Python FastAPI pods, manages network routing via ClusterIP/NodePort services, and injects database credentials securely as environment variables.

### Layer 3: Packaging & Infrastructure Automation (Blueprints & Supply Chain)

#### 6. Helm — *The Standardized Franchise Blueprint Generator*
* **The Problem It Solves:** Running a restaurant requires dozens of separate instruction sheets: one for the front counter (`Service`), one for staffing levels (`Deployment`), one for health inspections (`Probes`), and one for sensor wiring (`ServiceMonitor`). If you want to open a small pop-up kiosk with 1 barista (`v1`) and later expand to a busy downtown café with 3 baristas (`v2`), manually editing five separate YAML instruction sheets every time is slow and error-prone.
* **In the Restaurant:** Helm is your **modular franchise blueprint generator**. Instead of writing static blueprints from scratch, you create a smart template folder called a **Helm Chart** (`helm/coffee-tracker/`). All the adjustable dials—how many baristas to staff (`replicaCount`), which recipe version to serve (`image.tag`), and which pantry key to use (`secretName`)—are gathered onto a single one-page order sheet called `values.yaml`. Change one number on that single sheet, and Helm automatically regenerates every underlying instruction manual cleanly.
* **Concrete Job in Coffee Tracker:** Packages our Deployment, Service, and ServiceMonitor manifests into a versioned, parameterized release (`coffee-tracker`).

#### 7. Crossplane — *The Automated Kitchen Plumbing & Supply Contractor*
* **The Problem It Solves:** Notice a subtle gap so far: Kubernetes is phenomenal at managing baristas (`stateless containers`), and Helm is great at templating barista instructions. **But who built the walk-in pantry (`PostgreSQL`) and wired up the plumbing?** Traditionally, developers had to file a ticket with an infrastructure team, wait days for a database administrator to manually install PostgreSQL, create a database, set a password, and email the credentials back.
* **In the Restaurant:** Crossplane is your **on-demand, automated kitchen plumbing and appliance contractor** integrated directly into the Operations Manager's office. Crossplane teaches Kubernetes a new trick: how to provision real infrastructure alongside application workers.
  * As a platform architect, you define a custom appliance menu (`CompositeResourceDefinition` + `Composition`) for a *"CoffeeDatabase"*.
  * Whenever a developer drops a simple one-page request slip (`Claim`) onto the manager's desk saying *"I need a small PostgreSQL pantry for coffee logs"*, Crossplane springs into action:
    1. Using **`provider-helm`**, Crossplane installs and starts the physical PostgreSQL refrigeration unit inside the cluster.
    2. Using **`provider-sql`** (`postgresql.sql.crossplane.io`), Crossplane connects to that unit, builds the exact `coffee_db` shelf, mints a dedicated barista keycard (database user & random password), and places that keycard directly inside Kubernetes's locked safe (`coffee-db-secret`).
* **Concrete Job in Coffee Tracker:** Provisions the PostgreSQL server, logical database, user role, and connection `Secret` declaratively via YAML manifests in `/crossplane`.

### Layer 4: GitOps & Observability (Governance & Live Telemetry)

#### 8. ArgoCD — *The Uncorruptible Quality & Franchise Inspector*
* **The Problem It Solves:** Even with Helm and Crossplane, someone still has to sit at a laptop and run `helm upgrade` or `kubectl apply` every time a change is made. Worse yet, what if an engineer logs into the cluster late at night during an emergency, manually tweaks a setting with `kubectl edit`, and forgets to tell anyone? Now the live cluster no longer matches the documentation—a dangerous problem known as **Configuration Drift**.
* **In the Restaurant:** ArgoCD is your **uncorruptible Quality and Franchise Inspector** who lives inside the building and holds a direct, read-only video link to your **Master Operations Bible (GitHub Repository)**.
  * You no longer give commands directly to the Floor Manager (`kubectl`). Instead, you write down your desired restaurant state in GitHub and push the commit.
  * Every few minutes (or seconds via webhook), ArgoCD compares every single detail of the physical kitchen against the Master Bible in Git.
  * Did you update `replicaCount` from `1` to `3` in Git? ArgoCD spots the difference (`OutOfSync`), instructs Helm and Kubernetes to open two new counters, and reports `Synced & Healthy`.
  * Did someone sneak into the kitchen and manually shut down a counter without updating Git? ArgoCD immediately detects the unauthorized tampering and restores the kitchen back to the exact state written in Git (**Self-Healing**).
* **Concrete Job in Coffee Tracker:** Continuously synchronizes `/crossplane`, `/helm`, and our monitoring stack from your GitHub fork into Minikube.

#### 9. K9s — *The Floor Manager's Live Walkie-Talkie & CCTV Console*
* **The Problem It Solves:** When running 15+ pods across four namespaces (`default`, `crossplane-system`, `argocd`, `monitoring`), typing long commands like `kubectl get pods -n crossplane-system` followed by `kubectl logs -f <pod-name>` becomes tedious and slows down troubleshooting.
* **In the Restaurant:** K9s is the Floor Manager's **real-time CCTV wall and instant two-way walkie-talkie**. Running directly in your Fedora terminal, K9s gives you a live, auto-refreshing X-ray view of the entire building. With a single keystroke, you can peer into any kitchen station (`Pods`), listen directly to what a barista is saying in real time (`l` for live logs), inspect wiring diagrams (`d` for describe), or open a shell inside a container (`s`). Best of all, K9s runs strictly on your Fedora host—consuming zero resources inside your Kubernetes cluster.
* **Concrete Job in Coffee Tracker:** Serves as your primary interactive cockpit for watching Crossplane provision PostgreSQL, verifying ArgoCD syncs, and debugging pods in real time.

#### 10. Prometheus & Grafana — *Smart Utility Meters & The Executive Wallboard*
* **The Problem It Solves:** K9s is incredible for answering *"What is happening right now?"*, especially when debugging a specific pod. However, K9s does not remember what happened three hours ago, nor does it aggregate business trends across multiple replicas. How many espressos were logged over the past 24 hours? Is response latency slowly creeping upward? Which roast style is trending?
* **In the Restaurant:** This duo works together as your **data analytics department**:
  * **Prometheus (*The Smart Utility & Order Counters*):** Imagine attaching digital flow meters to every espresso machine, power meters to every refrigerator, and click-counters to every cash register. Every 15 seconds, Prometheus walks through the kitchen, reads the numbers off every meter (`/metrics` endpoint), and records them with a timestamp in a high-speed time-series database.
  * **Grafana (*The Executive Digital Wallboard*):** Raw timestamped numbers are hard for humans to read. Grafana mounts a sleek, interactive digital display on the office wall, queries Prometheus using PromQL, and renders live gauges, traffic graphs, error-rate alerts, and coffee-rating leaderboards right in your Fedora web browser.
* **Concrete Job in Coffee Tracker:** Prometheus scrapes both Kubernetes cluster health and custom FastAPI coffee-logging metrics via a `ServiceMonitor`, while Grafana visualizes them in an importable dashboard.

## 📊 Master Responsibility Matrix

Use this quick-reference table whenever you want to verify **which tool owns which responsibility** across our stack:

| Tool / Technology | Restaurant Analogy | Architectural Layer | Primary Responsibility in Coffee Tracker | Runs Where? |
| :--- | :--- | :--- | :--- | :--- |
| **Python (FastAPI)** | Head Barista & Chef | Application Logic | Implements REST API (`GET`/`POST` coffees), validates data, exposes `/metrics`. | Inside App Pods |
| **PostgreSQL (SQL)** | Walk-In Pantry & Ledger | Data Persistence | Stores structured coffee tasting records (`coffee_logs`) durably across restarts. | Inside DB Pod |
| **Podman** | Vacuum-Sealed Meal Box | Packaging & Build | Builds rootless, reproducible OCI container images from `app/Containerfile`. | Fedora Host |
| **Minikube** | Full-Scale Test Kitchen | Local Infrastructure | Simulates a complete multi-namespace Kubernetes cluster on a single laptop. | Fedora Host |
| **Kubernetes (`kubectl`)** | Floor & Ops Manager | Container Orchestration | Schedules pods, restarts crashed containers, routes traffic, injects `Secrets`. | Minikube Cluster |
| **Helm** | Franchise Blueprint Tool | Application Packaging | Templates K8s manifests into a reusable chart controlled via `values.yaml`. | CLI / ArgoCD |
| **Crossplane** | Automated Plumbing & Supply | Infrastructure as Code | Provisioned PostgreSQL server (`provider-helm`), DB/user (`provider-sql`), and `Secret`. | `crossplane-system` |
| **ArgoCD** | Uncorruptible Inspector | GitOps Delivery | Watches GitHub repo, auto-deploys changes, and heals manual configuration drift. | `argocd` Namespace |
| **K9s** | Live Walkie-Talkie & CCTV | Cluster Operations | Provides fast, keyboard-driven terminal UI for inspecting pods, logs, and CRDs. | Fedora Host |
| **Prometheus** | Smart Utility Meters | Telemetry Collection | Scrapes time-series CPU, RAM, HTTP latency, and custom coffee metrics every 15s. | `monitoring` NS |
| **Grafana** | Executive Wallboard | Visualization | Queries Prometheus to display interactive health and coffee analytics dashboards. | `monitoring` NS |

## 🔄 How They Work Together: A Day in the Life of a Single Feature

To cement how cleanly these ten roles collaborate without overlapping, trace what happens when you introduce a single change—for example, **scaling the Coffee Tracker API from 1 replica to 3 replicas during a busy morning rush**:

1. **You (The Owner)** open `helm/coffee-tracker/values.yaml` in your editor on Fedora, change `replicaCount: 1` to `replicaCount: 3`, and run `git push` to **GitHub**. You never touch `kubectl scale` or `helm upgrade`.
2. **ArgoCD (The Inspector)** notices that the Master Recipe Book on GitHub now specifies `3` baristas, whereas the live kitchen only has `1`. It marks the application `OutOfSync` and immediately invokes **Helm**.
3. **Helm (The Blueprint Generator)** re-renders the `Deployment` manifest with `replicas: 3` while keeping the exact same reference to Crossplane's `coffee-db-secret`.
4. **Kubernetes (The Floor Manager)** receives the updated blueprint and spins up two new **Podman**-built FastAPI containers (`Pods`).
5. **Crossplane (The Supply Contractor)** checks the `CoffeeDatabase` claim, sees that the **PostgreSQL** pantry is already healthy and its secret exists, and leaves the database untouched—zero downtime, zero data loss.
6. **Kubernetes `Service` (The Front Host)** automatically adds the two new baristas to its rotation, balancing incoming customer requests across all three pods.
7. **K9s (Your CCTV Console)** immediately displays three green `Running` pods in your terminal window.
8. **Prometheus & Grafana (Meters & Wallboard)** automatically discover the two new pods via the `ServiceMonitor`, begin scraping their `/metrics` endpoints, and update your browser dashboard to reflect the expanded capacity.

> [!TIP]
> **Key Takeaway:** Notice how **every tool has exactly one clear boundary**. Podman packages code; Crossplane creates stateful infrastructure; Helm templates stateless workloads; ArgoCD synchronizes Git with the cluster; Kubernetes runs the containers; K9s lets you inspect them; and Prometheus + Grafana measure them over time.


> **Ready to prepare your Fedora workstation?** Move on to **Chapter 3: Free Local Setup on Fedora Linux**, where we install every CLI tool, configure rootless Podman for Minikube, and verify your system resources.

---

# 3. Free Setup on Fedora (including K9s)

Running a modern Kubernetes local lab requires a solid hardware foundation as well as the relevant container and orchestration tools. The following describes how to set up such an environment on Fedora Linux.

## 3.1 Hardware Recommendations

To ensure the smooth operation of a local Kubernetes cluster, including a complete monitoring stack (such as Prometheus and Grafana), the following minimum requirements should be met:

*   **Memory (RAM):** At least **8 to 12 GB of RAM** (16 GB is recommended if additional IDEs or other microservices are running).
*   **Processor (CPU):** A 4-core processor (x86_64 or ARM64 with appropriate virtualization support).
*   **Storage:** At least 20–30 GB of free disk space (preferably SSD) for container images and volumes.

## 3.2 Installing the Tools via `dnf`

Fedora uses the `dnf` package manager. The core components (`podman`, `kubectl`, `minikube`, `helm`, and `k9s`) can be installed directly from the official repositories or standard package sources.

### Update the System and Install Packages

Open a terminal and start by running a system update:

```bash
sudo dnf upgrade --refresh
```

Then install the required packages:

```bash
sudo dnf install -y podman kubectl minikube helm k9s
```

*Note on the installed components:*
*   **Podman:** A daemonless container engine alternative that is compatible with Docker.
*   **kubectl:** The official Kubernetes command-line tool.
*   **Minikube:** A tool that runs a local, single-node Kubernetes cluster on your computer.
*   **Helm:** The package manager for Kubernetes.
*   **K9s:** A text-based terminal user interface (TUI) for managing and monitoring Kubernetes clusters.

## 3.3 Starting Minikube with Rootless Podman

Traditionally, container clusters require significant root privileges. On Fedora, Minikube can be run securely and in isolation in what is known as **rootless** mode using Podman, so that no administrator privileges are required for the container daemon.

### Steps to Start:

1.  **Check the Podman socket (if necessary):**
    Ensure that the user Podman socket is active:
    ```bash
    systemctl --user enable --now podman.socket
    ```

2.  **Start Minikube with the Podman driver:**
    Explicitly start the local cluster using the Podman driver:
    ```bash
    minikube start --driver=podman
    ```
    *Since this command is executed in rootless mode, the VM or container runs under your normal user privileges.*

3.  **Check the status:**
    Check whether the cluster has started up properly:
    ```bash
    minikube status
    kubectl cluster-info
    ```

4.  **Start K9s:**
    To monitor and manage the newly deployed cluster directly via the terminal interface, run `k9s`:
    ```bash
    k9s
    ```
    K9s automatically connects to the current `kubectl` context and displays pods, deployments, and the resource usage (CPU/RAM) of the monitoring stack.

---

# 4. The Application & Data Model (Python, PostgreSQL & Metrics)

With your local Fedora workstation configured and your rootless Minikube cluster running, it is time to examine the core business logic of our cloud-native system: **the Coffee Tracker application**. 

Before we wrap anything in containers, write Kubernetes manifests, or configure GitOps pipelines, we must build an application that is inherently **cloud-native by design**. In modern distributed systems, an application cannot treat its runtime environment as a static, single-server machine. Pods are ephemeral—Kubernetes can terminate, restart, or scale them horizontally at any moment. Consequently, our Python codebase must adhere to three foundational architectural rules:

1. **Stateless Execution:** Zero coffee logs or user sessions may be stored on the container's local filesystem. Every piece of state must be persisted externally inside our **PostgreSQL** database.
2. **Externalized Configuration (Twelve-Factor App Principle III):** Database hostnames, ports, usernames, and passwords must never be hardcoded into Python files or committed to Git. Instead, the application reads all connection parameters dynamically from **environment variables** injected at runtime by Kubernetes `Secrets`.
3. **Built-in Observability:** The application must expose structured health checks for Kubernetes (`liveness` and `readiness` probes) alongside real-time telemetry at `/metrics` so **Prometheus** can scrape both HTTP traffic performance and custom coffee-tasting domain metrics.

In this chapter, we will dissect the complete repository directory tree, walk through the relational PostgreSQL schema (`coffee_logs`), inspect every line of the **FastAPI** codebase (`app/main.py` and `app/database.py`), and explore how Prometheus instrumentation works under the hood.

## 4.1 Complete Repository Directory Structure

To keep responsibilities cleanly separated across tools and teams, our GitHub repository (`cloud-native-coffee-tracker`) is organized into five domain-specific directories. Each directory corresponds directly to one of the operational phases in this learning lab:

```text
cloud-native-coffee-tracker/
├── README.md                           # Complete step-by-step zero-to-GitOps tutorial
├── LICENSE                             # Open-source MIT license
├── .gitignore                          # Excludes __pycache__, .venv, and local test artifacts
│
├── app/                                # PHASE 1: Python Application & Rootless Podman Image
│   ├── main.py                         # FastAPI web service, REST endpoints & Prometheus metrics
│   ├── database.py                     # PostgreSQL connection management & table initialization
│   ├── models.py                       # Pydantic validation schemas for incoming/outgoing JSON
│   ├── requirements.txt                # Pinned Python dependencies for reproducible builds
│   └── Containerfile                   # Multi-layered, rootless image recipe for Fedora/Podman
│
├── crossplane/                         # PHASE 2: Declarative PostgreSQL Infrastructure (IaC)
│   ├── 01-providers.yaml               # Installs provider-helm and provider-sql into Crossplane
│   ├── 02-xrd.yaml                     # Defines custom Kubernetes API: CoffeeDatabase (XRD)
│   ├── 03-composition.yaml             # Blueprint: Spins up PostgreSQL, creates DB/Role & Secret
│   └── 04-claim.yaml                   # Developer self-service request for the coffee database
│
├── helm/                               # PHASE 3: Parameterized Kubernetes Packaging
│   └── coffee-tracker/
│       ├── Chart.yaml                  # Chart metadata, version, and appVersion
│       ├── values.yaml                 # Central configuration knobs (replicas, image tag, secret)
│       └── templates/
│           ├── _helpers.tpl            # Reusable Helm template naming helpers
│           ├── deployment.yaml         # Manages Python pods & mounts Crossplane DB Secret
│           ├── service.yaml            # Exposes the Python pods internally via ClusterIP
│           └── servicemonitor.yaml     # Instructs Prometheus to scrape /metrics every 15s
│
├── argocd/                             # PHASE 4 & 5: GitOps Continuous Delivery
│   ├── app-coffee-tracker.yaml         # Synchronizes /crossplane and /helm from your Git repo
│   └── app-monitoring.yaml             # Deploys resource-tuned kube-prometheus-stack
│
└── monitoring/                         # PHASE 5: Pre-Built Observability Dashboards
    └── coffee-dashboard.json           # Importable Grafana JSON dashboard for coffee analytics
```

### Why This Separation Matters
Notice how cleanly the concerns are isolated:
* **Developers** working on new API features only touch `/app`.
* **Platform Engineers** defining database standards manage `/crossplane`.
* **Release Engineers** tuning replica counts or resource limits adjust `/helm/coffee-tracker/values.yaml`.
* **ArgoCD** watches the entire repository and reconciles all layers seamlessly.

## 4.2 Relational Data Model (`coffee_logs` in PostgreSQL)

### Why PostgreSQL Instead of an Embedded Database?
When building local Python prototypes, developers often reach for SQLite or DuckDB because they store data inside a single local file. However, in a Kubernetes environment, file-based databases break down immediately:
* When ArgoCD scales our Coffee Tracker from `1` replica to `3` replicas, three separate Python containers run simultaneously.
* Two containers cannot safely write to the same local file without locking conflicts or data corruption.
* Furthermore, **Crossplane's `provider-sql`** is designed to provision and manage true network-accessible relational engines such as **PostgreSQL**, managing logical databases, roles, and password secrets over TCP/IP.

By using PostgreSQL, any number of Python pods can read and write coffee tastings concurrently over port `5432` with full ACID transactional guarantees.

### The `coffee_logs` Table Schema

Our application stores every tasting entry inside a PostgreSQL database named `coffee_db` within a single, well-structured table called `coffee_logs`. Below is the exact SQL Data Definition Language (DDL) statement that our application executes idempotently upon startup:

```sql
CREATE TABLE IF NOT EXISTS coffee_logs (
    id SERIAL PRIMARY KEY,
    bean_name VARCHAR(120) NOT NULL,
    roastery VARCHAR(120) NOT NULL,
    origin_country VARCHAR(80) DEFAULT 'Unknown',
    brew_method VARCHAR(60) NOT NULL,
    rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
    tasting_notes TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_coffee_logs_brew_method ON coffee_logs(brew_method);
CREATE INDEX IF NOT EXISTS idx_coffee_logs_rating ON coffee_logs(rating);
```

### Column-by-Column Breakdown

| Column Name | PostgreSQL Type | Constraints & Default | Purpose & Design Rationale |
| :--- | :--- | :--- | :--- |
| **`id`** | `SERIAL` | `PRIMARY KEY` | Auto-incrementing unique integer identifier for every logged tasting session. |
| **`bean_name`** | `VARCHAR(120)` | `NOT NULL` | Name or lot of the coffee bean (e.g., *"Ethiopia Yirgacheffe Kochere"*). |
| **`roastery`** | `VARCHAR(120)` | `NOT NULL` | Name of the coffee roaster (e.g., *"Hoppenworth & Ploch"*). |
| **`origin_country`** | `VARCHAR(80)` | `DEFAULT 'Unknown'` | Country or region of origin (e.g., *"Ethiopia"*, *"Colombia"*, *"Kenya"*). |
| **`brew_method`** | `VARCHAR(60)` | `NOT NULL` | Extraction method used (e.g., *"V60 Pour Over"*, *"Espresso"*, *"AeroPress"*). |
| **`rating`** | `INTEGER` | `NOT NULL`, `CHECK (1..5)` | Enforces data integrity directly in SQL so no score outside `1` to `5` can ever be saved. |
| **`tasting_notes`** | `TEXT` | Nullable | Free-form sensory notes (e.g., *"Bergamot, jasmine, bright citrus acidity"*). |
| **`created_at`** | `TIMESTAMPTZ` | `DEFAULT CURRENT_TIMESTAMP` | Timezone-aware UTC timestamp recording exactly when the tasting was logged. |

### Sample JSON Payload & SQL Row Representation

When a user submits a new coffee tasting via our REST API (`POST /coffees`), the JSON payload looks like this:

```json
{
  "bean_name": "Ethiopia Yirgacheffe Worka Sakaro",
  "roastery": "The Barn Berlin",
  "origin_country": "Ethiopia",
  "brew_method": "V60 Pour Over",
  "rating": 5,
  "tasting_notes": "Floral jasmine aroma, white peach sweetness, crisp tea-like finish"
}
```

Once persisted in PostgreSQL, querying `SELECT * FROM coffee_logs;` returns the enriched record complete with its server-generated `id` and UTC `created_at` timestamp:

```text
 id |             bean_name             |    roastery     | origin_country |  brew_method   | rating |                          tasting_notes                           |          created_at           
----+-----------------------------------+-----------------+----------------+----------------+--------+------------------------------------------------------------------+-------------------------------
  1 | Ethiopia Yirgacheffe Worka Sakaro | The Barn Berlin | Ethiopia       | V60 Pour Over  |      5 | Floral jasmine aroma, white peach sweetness, crisp tea-like...   | 2026-12-07 21:15:42.194821+00
```

## 4.3 Inspecting the Python Codebase (`/app`)

Our Python service is split into clean, modular files inside `/app`. Let's examine each file in detail so you understand how configuration, validation, database persistence, and Prometheus metrics work together.

### 1. Pinned Dependencies (`app/requirements.txt`)
In container builds, unpinned packages (`fastapi` without a version) can silently break builds months later when upstream libraries introduce breaking changes. We pin explicit, compatible versions:

```text
fastapi==0.115.6
uvicorn[standard]==0.34.0
psycopg2-binary==2.9.10
pydantic==2.10.4
prometheus-fastapi-instrumentator==7.0.2
prometheus-client==0.21.1
```

* **`fastapi` & `uvicorn`:** High-performance ASGI web framework and lightning-fast server with built-in OpenAPI/Swagger documentation at `/docs`.
* **`psycopg2-binary`:** The industry-standard PostgreSQL adapter for Python.
* **`pydantic`:** Enforces strict runtime type validation on incoming JSON requests before any SQL query is executed.
* **`prometheus-fastapi-instrumentator` & `prometheus-client`:** Automatically tracks HTTP request counts, latencies, and status codes while allowing us to register custom coffee-specific counters and gauges.

### 2. Data Validation Schemas (`app/models.py`)
Using Pydantic models guarantees that malformed API requests are rejected immediately with clean `HTTP 422 Unprocessable Entity` responses:

```python
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class CoffeeCreate(BaseModel):
    """Schema for validating incoming POST /coffees payloads."""
    bean_name: str = Field(..., min_length=2, max_length=120, examples=["Kenya Nyeri AA"])
    roastery: str = Field(..., min_length=2, max_length=120, examples=["Five Elephant"])
    origin_country: str = Field(default="Unknown", max_length=80, examples=["Kenya"])
    brew_method: str = Field(..., min_length=2, max_length=60, examples=["Espresso"])
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 (poor) to 5 (exceptional)")
    tasting_notes: Optional[str] = Field(default=None, max_length=1000, examples=["Blackcurrant, grapefruit"])


class CoffeeResponse(CoffeeCreate):
    """Schema for serializing database rows returned to the client."""
    id: int
    created_at: datetime
```

### 3. Cloud-Native Database Layer (`app/database.py`)
Look closely at how `app/database.py` retrieves its connection credentials. There are **no hardcoded secrets**. Instead, it reads `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` from OS environment variables—which Kubernetes will populate directly from the `coffee-db-secret` generated by Crossplane:

```python
import os
import time
import logging
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger("coffee-tracker.db")


def get_db_config() -> dict:
    """Reads PostgreSQL connection settings from Kubernetes-injected environment variables."""
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "dbname": os.getenv("DB_NAME", "coffee_db"),
        "user": os.getenv("DB_USER", "coffee_user"),
        "password": os.getenv("DB_PASSWORD", "localdevpassword"),
    }


def get_connection():
    """Creates a new PostgreSQL connection returning rows as Python dictionaries."""
    config = get_db_config()
    return psycopg2.connect(**config, cursor_factory=RealDictCursor)


def init_db(max_retries: int = 10, retry_delay: int = 3) -> None:
    """
    Initializes the coffee_logs table on application startup.
    Includes a retry loop because in Kubernetes, the Python pod may start
    a few seconds before Crossplane finishes provisioning PostgreSQL.
    """
    ddl_query = """
    CREATE TABLE IF NOT EXISTS coffee_logs (
        id SERIAL PRIMARY KEY,
        bean_name VARCHAR(120) NOT NULL,
        roastery VARCHAR(120) NOT NULL,
        origin_country VARCHAR(80) DEFAULT 'Unknown',
        brew_method VARCHAR(60) NOT NULL,
        rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
        tasting_notes TEXT,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_coffee_logs_brew_method ON coffee_logs(brew_method);
    """

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Connecting to PostgreSQL (attempt {attempt}/{max_retries})...")
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl_query)
                conn.commit()
            logger.info("Database schema verified and ready.")
            return
        except psycopg2.OperationalError as exc:
            logger.warning(f"PostgreSQL not ready yet: {exc}. Retrying in {retry_delay}s...")
            time.sleep(retry_delay)

    raise RuntimeError("Could not connect to PostgreSQL after maximum retries.")
```

> [!IMPORTANT]
> **Why the Startup Retry Loop Matters in Kubernetes:**
> In Kubernetes, pods start asynchronously. When ArgoCD deploys both your `CoffeeDatabase` claim and your Python `Deployment` at the exact same moment, your Python pod will boot in ~1 second, while the PostgreSQL container needs ~10–15 seconds to initialize its data directory. Without a retry loop in `init_db()`, the Python container would crash immediately and enter a `CrashLoopBackOff` state. Graceful retry logic makes our application resilient to startup race conditions!

### 4. FastAPI Endpoints & Prometheus Instrumentation (`app/main.py`)

Now let's examine `app/main.py`. Alongside standard CRUD endpoints, notice how we define **custom Prometheus business metrics** (`COFFEE_LOGS_CREATED` and `COFFEE_RATING_SUMMARY`) in addition to automatic HTTP metrics:

```python
import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, status
from prometheus_client import Counter, Summary
from prometheus_fastapi_instrumentator import Instrumentator

from database import get_connection, init_db
from models import CoffeeCreate, CoffeeResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("coffee-tracker.api")

# --- Custom Prometheus Business Metrics ---
COFFEE_LOGS_CREATED = Counter(
    name="coffee_logs_created_total",
    documentation="Total number of coffee tastings logged, labeled by brew method and roastery",
    labelnames=["brew_method", "roastery"],
)

COFFEE_RATING_SUMMARY = Summary(
    name="coffee_rating_score",
    documentation="Distribution and average of coffee tasting ratings (1 to 5)",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs database initialization safely before accepting HTTP traffic."""
    init_db()
    yield


app = FastAPI(
    title="Cloud-Native Coffee Tracker API",
    description="Zero-to-GitOps learning application running on Fedora, Minikube, Crossplane, and ArgoCD.",
    version="1.0.0",
    lifespan=lifespan,
)

# Automatically instruments all FastAPI routes and exposes /metrics
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics", "/healthz"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/healthz", tags=["Operations"])
def health_check():
    """
    Kubernetes Liveness & Readiness Probe endpoint.
    Verifies both that the Python process is alive and PostgreSQL responds to SELECT 1.
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return {"status": "healthy", "database": "connected"}
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable",
        )


@app.get("/", tags=["General"])
def root():
    """Welcome endpoint providing quick navigation links."""
    return {
        "application": "Cloud-Native Coffee Tracker",
        "version": "1.0.0",
        "docs_url": "/docs",
        "metrics_url": "/metrics",
        "health_url": "/healthz",
    }


@app.post(
    "/coffees",
    response_model=CoffeeResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Coffee Logs"],
)
def create_coffee_log(entry: CoffeeCreate):
    """Inserts a new coffee tasting into PostgreSQL and increments Prometheus metrics."""
    insert_sql = """
        INSERT INTO coffee_logs (bean_name, roastery, origin_country, brew_method, rating, tasting_notes)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    insert_sql,
                    (
                        entry.bean_name,
                        entry.roastery,
                        entry.origin_country,
                        entry.brew_method,
                        entry.rating,
                        entry.tasting_notes,
                    ),
                )
                new_row = cur.fetchone()
            conn.commit()

        # Update custom Prometheus metrics
        COFFEE_LOGS_CREATED.labels(
            brew_method=entry.brew_method,
            roastery=entry.roastery,
        ).inc()
        COFFEE_RATING_SUMMARY.observe(entry.rating)

        logger.info(f"Logged coffee '{entry.bean_name}' ({entry.brew_method}) - Rating: {entry.rating}/5")
        return new_row

    except Exception as exc:
        logger.error(f"Failed to insert coffee log: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist coffee tasting in PostgreSQL.",
        )


@app.get("/coffees", response_model=List[CoffeeResponse], tags=["Coffee Logs"])
def list_coffee_logs(limit: int = 50):
    """Retrieves the most recent coffee tastings ordered by creation timestamp."""
    select_sql = """
        SELECT id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at
        FROM coffee_logs
        ORDER BY created_at DESC
        LIMIT %s;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(select_sql, (limit,))
                rows = cur.fetchall()
        return rows
    except Exception as exc:
        logger.error(f"Failed to fetch coffee logs: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve coffee tastings from PostgreSQL.",
        )


@app.get("/coffees/stats", tags=["Analytics"])
def coffee_statistics():
    """Aggregates tasting statistics directly in PostgreSQL via SQL GROUP BY."""
    stats_sql = """
        SELECT
            brew_method,
            COUNT(*) AS total_brews,
            ROUND(AVG(rating)::numeric, 2) AS average_rating
        FROM coffee_logs
        GROUP BY brew_method
        ORDER BY total_brews DESC;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(stats_sql)
                breakdown = cur.fetchall()
        return {"brew_method_breakdown": breakdown}
    except Exception as exc:
        logger.error(f"Failed to calculate statistics: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to calculate coffee statistics.",
        )
```

## 4.4 API Endpoint Reference

Once deployed, FastAPI automatically generates an interactive Swagger UI at `http://<service-url>/docs`, allowing you to test every route directly from your browser without writing `curl` commands:

| HTTP Method | Route | Request Body / Query | Response Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`GET`** | `/` | None | `200 OK` | Returns service metadata and links to `/docs`, `/metrics`, and `/healthz`. |
| **`GET`** | `/healthz` | None | `200 OK` / `503` | Kubernetes readiness/liveness probe; executes `SELECT 1` against PostgreSQL. |
| **`POST`** | `/coffees` | JSON (`CoffeeCreate`) | `201 Created` | Validates input, inserts row into `coffee_logs`, and updates Prometheus counters. |
| **`GET`** | `/coffees` | `?limit=50` (optional) | `200 OK` | Returns a JSON list of stored coffee tastings sorted newest first. |
| **`GET`** | `/coffees/stats` | None | `200 OK` | Executes a SQL `GROUP BY` aggregation showing brew counts and average ratings. |
| **`GET`** | `/metrics` | None | `200 OK` | Exposes plain-text Prometheus time-series metrics for scraping. |

## 4.5 Deep Dive: How the `/metrics` Endpoint Powers Prometheus & Grafana

Observability is a core pillar of this learning lab. Rather than treating monitoring as an external black box, we instrumented our FastAPI application directly so that **Prometheus** receives two distinct categories of telemetry every 15 seconds:

### 1. Golden Signals (Technical RED Metrics)
Provided automatically by `prometheus-fastapi-instrumentator`, these metrics measure the health of the web service itself:
* **Rate (`http_requests_total`):** How many HTTP requests per second hit `/coffees` vs. `/coffees/stats`.
* **Errors (`http_requests_total{status=~"5.."}`):** Whether PostgreSQL timeouts or bugs are causing `HTTP 500` server errors.
* **Duration (`http_request_duration_seconds_bucket`):** Histogram buckets measuring whether API responses complete in `< 10ms` or degrade under load.

### 2. Custom Domain Metrics (Coffee Business Telemetry)
Defined explicitly in `app/main.py` using `prometheus_client`:
* **`coffee_logs_created_total{brew_method="...", roastery="..."}`:** A monotonically increasing `Counter` partitioned by labels. In Grafana, this lets you plot charts answering questions like *"Which brew method is most popular today?"* or *"How many coffees from local roasteries were logged this week?"*
* **`coffee_rating_score_sum` & `coffee_rating_score_count`:** A `Summary` metric tracking every rating submitted (`1` to `5`). Dividing `sum` by `count` in PromQL (`coffee_rating_score_sum / coffee_rating_score_count`) gives you a real-time rolling average rating across all logged beans.

### Sample `/metrics` Output
When Prometheus sends an HTTP `GET /metrics` request to your Python pod, FastAPI responds with the standard OpenMetrics plain-text exposition format:

```text
# HELP coffee_logs_created_total Total number of coffee tastings logged, labeled by brew method and roastery
# TYPE coffee_logs_created_total counter
coffee_logs_created_total{brew_method="V60 Pour Over",roastery="The Barn Berlin"} 3.0
coffee_logs_created_total{brew_method="Espresso",roastery="Five Elephant"} 5.0

# HELP coffee_rating_score Distribution and average of coffee tasting ratings (1 to 5)
# TYPE coffee_rating_score summary
coffee_rating_score_count 8.0
coffee_rating_score_sum 37.0

# HELP http_requests_total Total number of requests by method, status and handler.
# TYPE http_requests_total counter
http_requests_total{handler="/coffees",method="POST",status="201"} 8.0
http_requests_total{handler="/coffees",method="GET",status="200"} 14.0
```

> [!TIP]
> **Checkpoint 4:** Before moving to containerization, verify that your `/app` folder contains `main.py`, `database.py`, `models.py`, and `requirements.txt`. Notice how every database credential is cleanly decoupled via `os.getenv()`—setting us up perfectly for **Phase 1: Rootless Containerization with Podman** in Chapter 5!

---

# 5. Phase 1: Containerization with Podman

> **From local Python source code to an immutable, rootless, security-hardened OCI container image ready for Kubernetes.**

## 5.1 Why Containerization—and Why Podman on Fedora?

In Chapter 4, you built the complete **Coffee Tracker** FastAPI service (`main.py`, `database.py`, `models.py`, and `requirements.txt`). Right now, however, that code only exists as raw text files on your Fedora workstation. If you handed those files to another engineer—or tried to schedule them onto a Kubernetes node—they would immediately fail unless the exact right version of Python, the `psycopg2` C-libraries, `fastapi`, and `uvicorn` happened to be pre-installed on the host operating system.

**Containerization** solves this "works on my machine" problem permanently by bundling your application code, its Python runtime, and all third-party libraries into a single, self-contained, immutable artifact called an **OCI (Open Container Initiative) Image**.

### Why Fedora + Podman Is the Gold Standard for Container Security

If you are coming from older tutorials, you might expect to install **Docker Desktop** and write a `Dockerfile`. On **Fedora Linux**, we use **Podman** and a **`Containerfile`** instead. While Podman uses the exact same syntax and OCI image format as Docker (meaning any `Dockerfile` works identically as a `Containerfile`), Podman's underlying architecture is fundamentally cleaner and safer:

1. **Daemonless Architecture:** Traditional Docker relies on a heavy background daemon (`dockerd`) running continuously as `root`. If that daemon crashes, every container dies; if an attacker compromises that daemon, they gain full `root` control over your laptop. Podman has **no background daemon**. Each container is launched as a standard child process of your terminal session, managed natively by Linux `systemd` and `cgroups v2`.
2. **True Rootless Execution:** On Fedora, Podman runs completely unprivileged under your regular user account (`UID 1000`). Using Linux **User Namespaces**, Podman maps `root` inside the container to your unprivileged user ID on the Fedora host. Even if malicious code somehow broke out of the container, it would have zero administrative privileges on your notebook.
3. **Native SELinux Enforcement:** Fedora ships with **SELinux (Security-Enhanced Linux)** enabled in `enforcing` mode by default. Podman automatically applies strict MCS (Multi-Category Security) SELinux labels (`container_t`) to every container process, preventing one container from reading files belonging to another container or your host `/home` directory.

```mermaid
flowchart LR
    subgraph FedoraHost ["Fedora Workstation (Unprivileged User UID 1000)"]
        Src["📁 /app Source Files<br/>(main.py, Containerfile)"]
        Podman["🦭 Podman Engine<br/>(Daemonless & Rootless)"]
        LocalStore[("📦 Local OCI Image Store<br/>~/.local/share/containers")]
    end

    subgraph MinikubeNode ["Minikube Cluster (Rootless Podman Driver)"]
        MKCache[("🗄️ Minikube Internal Registry<br/>(containerd / CRI-O Image Cache)")]
        Pod["🚀 Kubernetes Pod<br/>(Runs coffee-tracker:v1)"]
    end

    Src -->|"1. podman build -t coffee-tracker:v1 ."| Podman
    Podman -->|"2. Stores immutable layers"| LocalStore
    LocalStore -->|"3. minikube image load coffee-tracker:v1"| MKCache
    MKCache -.->|"4. imagePullPolicy: Never / IfNotPresent"| Pod
```

## 5.2 Complete `Containerfile` & `.containerignore`

Before writing the `Containerfile`, we must create a `.containerignore` file inside `/app`. Just like `.gitignore` prevents temporary files from polluting your Git commits, `.containerignore` prevents local Python virtual environments, caches, and secrets from being copied into your container image—keeping the image small, fast, and secure.

### Step 1: Create `app/.containerignore`

Save the following file inside your `app/` directory:

```text
# Ignore local Python virtual environments and bytecode caches
__pycache__/
*.py[cod]
*$py.class
.venv/
venv/
env/

# Ignore local environment secrets and IDE files
.env
.vscode/
.idea/
*.log
```

### Step 2: Create `app/Containerfile`

Now create `app/Containerfile` (note the capital `C`, with no file extension). Every single line in this file has been deliberately chosen for security, small image size, and fast rebuild times:

```dockerfile
# 1. Base Image: Official lightweight Python 3.11 on Debian Bookworm Slim
FROM docker.io/library/python:3.11-slim-bookworm

# 2. Metadata labels following OCI standards
LABEL org.opencontainers.image.title="Cloud-Native Coffee Tracker"
LABEL org.opencontainers.image.description="FastAPI + PostgreSQL + Prometheus learning app"
LABEL org.opencontainers.image.version="1.0.0"

# 3. Prevent Python from writing .pyc files and enable unbuffered stdout/stderr logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 4. Set the working directory inside the container
WORKDIR /app

# 5. Create a dedicated non-root system user and group (UID 1001 / GID 1001)
RUN groupadd --gid 1001 coffeeuser && \
    useradd --uid 1001 --gid 1001 --shell /bin/bash --create-home coffeeuser

# 6. Copy only requirements.txt first to maximize Podman layer caching
COPY requirements.txt .

# 7. Install Python dependencies globally inside the image
RUN pip install --no-cache-dir -r requirements.txt

# 8. Copy application source code and assign ownership to our non-root user
COPY --chown=coffeeuser:coffeeuser main.py database.py models.py ./

# 9. Switch execution context from root to non-root user
USER 1001

# 10. Document the network port Uvicorn listens on
EXPOSE 8000

# 11. Define container startup command using exec form (PID 1)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 5.3 Line-by-Line Deep Dive: How the `Containerfile` Works

Understanding *why* each instruction exists separates someone who copy-pastes YAML from a genuine Cloud-Native Engineer. Let us dissect all 11 blocks in detail.

### Line 1: `FROM docker.io/library/python:3.11-slim-bookworm`
* **Explicit Registry Prefix (`docker.io/library/`):** Unlike Docker, which silently assumes Docker Hub when you write `python:3.11`, Fedora's Podman configuration (`/etc/containers/registries.conf`) searches multiple registries (`registry.fedoraproject.org`, `registry.access.redhat.com`, `docker.io`) and may prompt interactively if the registry name is ambiguous. Specifying `docker.io/library/` guarantees non-interactive, deterministic pulls every single time.
* **Why `-slim-bookworm` instead of `latest` or `-alpine`?**
  * The default `python:3.11` image is over **1 GB** because it includes compilers, documentation, and GUI headers you never need in production. `slim-bookworm` strips those out, shrinking the base image to roughly **130 MB**.
  * Why not `alpine` (~50 MB)? Alpine Linux uses `musl libc` instead of standard `glibc`. Pre-compiled Python wheels (especially database drivers and data libraries) are built against `glibc`. Using `alpine` often forces `pip` to compile C extensions from source during build time, resulting in slow builds and subtle runtime bugs. `slim-bookworm` gives you the ideal balance of small size and 100% `glibc` compatibility.

### Line 2: `LABEL org.opencontainers.image.*`
* Labels attach searchable key-value metadata directly to the image manifest. Tools like Podman, Kubernetes, and security scanners inspect these labels to identify what software is running inside a container without needing to exec into it.

### Line 3: Python Runtime Environment Variables (`ENV`)
* **`PYTHONDONTWRITEBYTECODE=1`:** Normally, Python compiles `.py` files into `.pyc` bytecode files inside `__pycache__` folders on disk. In an immutable container filesystem, writing temporary bytecode files wastes disk I/O and can fail if Kubernetes mounts the root filesystem as `readOnlyRootFilesystem: true`.
* **`PYTHONUNBUFFERED=1`:** By default, Python buffers `stdout` and `stderr` output in memory before flushing it to the terminal. Inside Kubernetes, buffered logs mean you might not see critical startup errors when running `kubectl logs` or inspecting logs in **K9s**. Setting `PYTHONUNBUFFERED=1` forces every `print()` and `logger.info()` call to appear in Kubernetes logs instantaneously.
* **`PIP_NO_CACHE_DIR=1`:** Prevents `pip` from storing downloaded `.whl` archives inside `/root/.cache/pip`, keeping the resulting image layer clean and compact.

### Line 4: `WORKDIR /app`
* Sets `/app` as the active directory inside the container image. If `/app` does not yet exist, Podman creates it automatically. All subsequent `COPY`, `RUN`, and `CMD` instructions execute relative to `/app`.

### Line 5: Creating a Non-Root User (`groupadd` & `useradd`)
```dockerfile
RUN groupadd --gid 1001 coffeeuser && \
    useradd --uid 1001 --gid 1001 --shell /bin/bash --create-home coffeeuser
```
* **Defense in Depth:** By default, processes inside a container execute as `root` (`UID 0`). Even though Fedora runs Podman in rootless mode on the host, running as `UID 0` *inside* the container violates the **Principle of Least Privilege** and fails strict Kubernetes `PodSecurityStandards` (`restricted` profile).
* By creating `coffeeuser` with explicit numeric ID `1001`, we ensure deterministic file ownership across Linux hosts and Kubernetes `securityContext` policies (`runAsNonRoot: true`, `runAsUser: 1001`).

### Lines 6 & 7: Dependency Caching (`COPY requirements.txt` before `COPY *.py`)
```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
* **How OCI Layer Caching Works:** Podman builds images layer by layer, hashing the inputs of each instruction. If the inputs to a layer have not changed since the last build, Podman reuses the cached layer in milliseconds.
* During development, you will edit `main.py` dozens of times while rarely touching `requirements.txt`. Because we copy and install `requirements.txt` *before* copying our Python source files, Podman caches the heavy `pip install` layer. Rebuilding your image after editing `main.py` will take **under 1 second** instead of downloading packages from PyPI all over again!

### Line 8: `COPY --chown=coffeeuser:coffeeuser main.py database.py models.py ./`
* Copies only the three required Python modules into `/app` and sets their file owner to `coffeeuser` (`1001:1001`) in a single atomic layer. Using `--chown` avoids creating an extra filesystem layer that a separate `RUN chown -R ...` command would introduce.

### Line 9: `USER 1001`
* Switches the active container user from `root` to `1001`. Notice we use the numeric `1001` rather than the string `coffeeuser`: Kubernetes security admission controllers verify numeric UIDs directly without needing to parse `/etc/passwd` inside the image.

### Line 10: `EXPOSE 8000`
* Acts as machine-readable documentation telling developers and orchestration tools that the application inside the container listens on TCP port `8000`. Note that `EXPOSE` does not actually publish the port to your Fedora host—that happens when you run `podman run -p` or create a Kubernetes `Service`.

### Line 11: `CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]`
* **Exec Form (`[...]`) vs. Shell Form:** Always write `CMD` as a JSON array (`["uvicorn", ...]`). When written as a JSON array, Podman launches `uvicorn` directly as **PID 1** inside the container. When Kubernetes later scales down or restarts your pod, it sends a `SIGTERM` signal to PID 1. Because `uvicorn` is PID 1, it receives `SIGTERM` immediately, finishes in-flight HTTP requests gracefully, and exits cleanly within milliseconds instead of hanging for 30 seconds until Kubernetes forcefully kills it (`SIGKILL`).
* **`--host 0.0.0.0`:** Inside a container, `127.0.0.1` (localhost) refers *only* to the container's own isolated network loopback interface. Binding Uvicorn to `0.0.0.0` instructs it to accept incoming connections from Kubernetes Services, Prometheus scrapers, and port-forwards arriving on the pod's virtual network interface.

## 5.4 Hands-On: Building & Testing Locally with Podman

Let us build the container image on your Fedora workstation and verify that it starts cleanly and enforces non-root security before we ever touch Kubernetes.

### Step 1: Build the Image

Open your terminal, navigate into the `app/` directory, and run `podman build`:

```bash
cd ~/cloud-native-coffee-tracker/app
podman build -t localhost/coffee-tracker:v1 .
```

**What happens during this command:**
1. Podman downloads `python:3.11-slim-bookworm` (only on the first build).
2. It executes each step in your `Containerfile`, creating read-only filesystem layers.
3. It tags the final image as `localhost/coffee-tracker:v1`.

Verify that your new image appears in Podman's local storage:

```bash
podman images
```

Expected output:
```text
REPOSITORY                    TAG     IMAGE ID      CREATED         SIZE
localhost/coffee-tracker      v1      a8f49c2d1e10  12 seconds ago  184 MB
```

### Step 2: Verify Non-Root Execution & Smoke-Test the Container

Before loading the image into Minikube, let us prove that our container truly runs as `UID 1001` (`coffeeuser`) and that FastAPI boots without syntax or import errors:

```bash
# 1. Verify the active user ID inside the container
podman run --rm localhost/coffee-tracker:v1 id
```

Expected output:
```text
uid=1001(coffeeuser) gid=1001(coffeeuser) groups=1001(coffeeuser)
```

Now run a quick detached smoke test on port `8000`. Since PostgreSQL is not running yet, the app will log connection retry attempts—which proves `uvicorn`, `FastAPI`, and `database.py` are all wired up properly:

```bash
# 2. Start container in background mapped to localhost:8000
podman run -d --name coffee-smoke-test -p 8000:8000 localhost/coffee-tracker:v1

# 3. Inspect live logs (Ctrl+C to exit logs)
podman logs coffee-smoke-test

# 4. Clean up the temporary test container
podman rm -f coffee-smoke-test
```

> [!NOTE]
> **Why did `coffee-smoke-test` log database connection errors?** That is completely expected! Our application is a strict Twelve-Factor app—it expects a PostgreSQL server at `DB_HOST`. In Chapter 6, Crossplane will automatically provision PostgreSQL and inject its credentials so your pods connect seamlessly on boot.

## 5.5 Loading the Local Image into Minikube (Zero External Registry Needed)

Here is a critical architectural detail that trips up almost every Kubernetes beginner: **Podman on your Fedora laptop and Minikube do NOT share the same image storage.**

Even though Minikube is running via the Podman driver, Minikube runs inside its own isolated container/VM boundary with its own internal container runtime (`containerd` or `CRI-O`). If you tell Kubernetes to deploy `localhost/coffee-tracker:v1` right now, Kubernetes will look inside Minikube's internal cache, fail to find it, attempt to download it from the public internet, and fail with an **`ImagePullBackOff`** error.

In enterprise environments, teams push images to Docker Hub, GitHub Container Registry (`ghcr.io`), or AWS ECR. Because our goal is a **100% free, self-contained local lab**, we transfer the image directly from Fedora's local Podman store into Minikube's internal image cache using a single command:

```bash
minikube image load localhost/coffee-tracker:v1
```

*(Note: Depending on your laptop's disk speed, copying the ~184 MB image archive into Minikube takes roughly 5–15 seconds.)*

### Verify the Image Inside Minikube

Confirm that Minikube's internal runtime now sees `localhost/coffee-tracker:v1`:

```bash
minikube image ls | grep coffee-tracker
```

Expected output:
```text
localhost/coffee-tracker:v1
```

> [!TIP]
> **Checkpoint — Phase 1 Complete!**
> You now have:
> 1. A security-hardened, 184 MB OCI container image (`localhost/coffee-tracker:v1`) built rootlessly on Fedora.
> 2. Verified non-root container execution (`UID 1001`).
> 3. The image pre-loaded inside Minikube's internal cache, ready to be scheduled by Kubernetes.
>
> **Important Rule for Later Chapters:** Whenever you modify your Python code in `/app` and rebuild (`podman build -t localhost/coffee-tracker:v2 .`), remember to run `minikube image load localhost/coffee-tracker:v2` so Minikube has the updated image!

## 5.6 Bonus: Inspecting Your Container Live with K9s (Preview)

Keep **K9s** open in a second terminal tab as we move into Phase 2. Run:

```bash
k9s
```

* Press `:images` (or type `:img`) and hit `Enter` inside K9s—you can browse every container image currently cached inside your Minikube node, including `localhost/coffee-tracker:v1`!
* Press `Esc` to return to the default Pod view, or `Ctrl+C` to exit K9s at any time.

> **Next Step:** Our application is packaged and waiting inside Minikube, but it still needs its database. Proceed to **Chapter 6: Phase 2 — Infrastructure as Code with Crossplane & PostgreSQL**, where we turn Kubernetes into a self-service database control plane.

---

# 6. Phase 2: Infrastructure as Code with Crossplane & PostgreSQL

In Chapter 5, you packaged your Python FastAPI application into a hardened, rootless container image (`coffee-tracker:v1`) and loaded it into Minikube's internal container cache. However, if you were to start that container right now, it would immediately fail to connect because **there is no PostgreSQL database running yet**.

In traditional workflows, solving this requires manual intervention or disconnected tooling: a database administrator manually provisions a server, creates a database and user via SQL commands, copies the password into a Slack message or password manager, and asks a developer to create a Kubernetes `Secret` by hand. That approach breaks automation, introduces human error, and makes it impossible to reproduce environments reliably.

In this chapter, you will turn Kubernetes into a **Universal Control Plane** using **Crossplane**. Instead of manually installing PostgreSQL or running imperative SQL scripts, you will declare a custom Kubernetes resource—`CoffeeDatabase`—in YAML. Crossplane will read that declaration and execute a **two-stage automated provisioning pipeline**:

1. **Stage 1 (`provider-helm`):** Crossplane installs a lightweight PostgreSQL server pod inside your Minikube cluster and configures its administrative credentials.
2. **Stage 2 (`provider-sql`):** Once the PostgreSQL server is online, Crossplane connects to it over the cluster network, creates a dedicated logical database (`coffee_db`), provisions a least-privilege application role (`coffee_user`), grants ownership permissions, and automatically writes the resulting host, port, database name, username, and password into a standard Kubernetes `Secret` (`coffee-db-secret`).

## 6.1 Core Crossplane Concepts: How Kubernetes Learns New Infrastructure Vocabulary

Before installing Crossplane, it helps to understand the four building blocks that allow Crossplane to extend Kubernetes beyond containers into databases, cloud services, and SaaS APIs:

```mermaid
flowchart TB
    classDef user fill:#2d3436,stroke:#dfe6e9,stroke-width:2px,color:#ffffff
    classDef cp fill:#0984e3,stroke:#74b9ff,stroke-width:2px,color:#ffffff
    classDef managed fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#ffffff
    classDef secret fill:#6c5ce7,stroke:#a29bfe,stroke-width:2px,color:#ffffff

    Claim["📜 1. Claim (04-claim.yaml)<br/>kind: CoffeeDatabase<br/>What the developer requests"]:::user
    XRD["📐 2. XRD (02-xrd.yaml)<br/>CompositeResourceDefinition<br/>Defines the custom API schema"]:::cp
    Comp["🏗️ 3. Composition (03-composition.yaml)<br/>The Platform Blueprint<br/>Maps 1 Claim to multiple resources"]:::cp

    subgraph Providers ["4. Crossplane Providers (01-providers.yaml)"]
        ProvHelm["🔌 provider-helm<br/>Deploys PostgreSQL Engine"]:::cp
        ProvSQL["🔌 provider-sql<br/>Configures DB, Role & Grants"]:::cp
    end

    subgraph Runtime ["Provisioned Infrastructure in Minikube"]
        PGPod[("🐘 PostgreSQL Pod & Service<br/>(postgres-coffee-engine)")]:::managed
        LogicDB["🗄️ Logical Database: coffee_db<br/>👤 Role: coffee_user"]:::managed
        K8sSec[["🔐 K8s Secret: coffee-db-secret<br/>(DB_HOST, DB_USER, DB_PASSWORD, DB_NAME)"]]:::secret
    end

    Claim -->|"Validated by"| XRD
    Claim -->|"Fulfilled by"| Comp
    Comp -->|"Creates Helm Release"| ProvHelm
    Comp -->|"Creates SQL Objects"| ProvSQL
    ProvHelm -->|"Starts"| PGPod
    ProvSQL -->|"Connects via TCP 5432"| PGPod
    ProvSQL -->|"Creates inside Engine"| LogicDB
    Comp -.->|"Publishes Connection Details"| K8sSec
```

| Crossplane Concept | Analogy in Our Restaurant | Technical Role in Kubernetes |
| :--- | :--- | :--- |
| **Provider** | Specialized Kitchen Contractor | A controller installed into Crossplane that knows how to talk to a specific external API (e.g., Helm charts, PostgreSQL SQL protocol, AWS, GCP). |
| **ProviderConfig** | Contractor Security Badge & Address | Holds the credentials and endpoint address that a Provider uses to authenticate against a target system (e.g., local Minikube cluster or PostgreSQL admin port). |
| **XRD (`CompositeResourceDefinition`)** | Official Menu Specification | Defines a brand-new Kubernetes API type (`kind: CoffeeDatabase`) and validates what parameters a developer is allowed to request (such as `storageSize` or `databaseName`). |
| **Composition** | Behind-the-Scenes Kitchen Blueprint | The platform engineering template that translates one simple `CoffeeDatabase` request into multiple low-level resources (a Helm release + a PostgreSQL Database + a PostgreSQL Role + a Secret). |
| **Claim (`CoffeeDatabase`)** | Customer Order Ticket | A short, developer-friendly YAML file placed inside the application namespace (`default`). Applying it triggers the entire provisioning chain. |

> [!NOTE]
> **Why `provider-sql` alone is not enough:** A common misconception among beginners is that `provider-sql` spins up a database server. In reality, `provider-sql` speaks the **SQL wire protocol**—it manages *logical objects inside an already-running database engine* (databases, users/roles, schemas, and privileges). By pairing `provider-helm` (which deploys the PostgreSQL container engine) with `provider-sql` (which configures the database and user inside it), you achieve 100% end-to-end database automation inside a single local Minikube cluster with zero cloud costs.

## 6.2 Step 1: Installing Crossplane into Minikube

Crossplane runs as a set of controllers inside a dedicated `crossplane-system` namespace. We install it using its official Helm chart.

### Add the Crossplane Helm Repository and Install Core

Run the following commands in your Fedora terminal:

```bash
helm repo add crossplane-stable https://charts.crossplane.io/stable
helm repo update

helm install crossplane crossplane-stable/crossplane \
  --namespace crossplane-system \
  --create-namespace \
  --wait
```

The `--wait` flag instructs Helm to pause until the core Crossplane pods (`crossplane` and `crossplane-rbac-manager`) are completely initialized and pass their readiness probes.

### Verify the Core Installation

Confirm that the Crossplane pods are running cleanly:

```bash
kubectl get pods -n crossplane-system
```

You should see two pods in the `Running` state:

```text
NAME                                       READY   STATUS    RESTARTS   AGE
crossplane-7d8f9b6c4d-x9k2p                1/1     Running   0          45s
crossplane-rbac-manager-6c5d8f7b9a-m4n7q   1/1     Running   0          45s
```

## 6.3 Step 2: Installing `provider-helm` and `provider-sql` (`01-providers.yaml`)

With the Crossplane core running, we need to install the two specialized plugins ("Providers") required for our two-stage PostgreSQL workflow, along with their necessary RBAC permissions and `ProviderConfig` objects.

### Understanding How PostgreSQL Is Selected in `provider-sql`

When you install `crossplane-contrib/provider-sql`, Crossplane automatically registers Custom Resource Definitions (CRDs) for **PostgreSQL**, **MySQL**, and **MSSQL** simultaneously. You do not pass a flag during installation to pick PostgreSQL. Instead, you select PostgreSQL by targeting its specific API group in your YAML manifests:

* `postgresql.sql.crossplane.io/v1alpha1` $
ightarrow$ Manages PostgreSQL `ProviderConfig`, `Database`, `Role`, and `Grant` resources.
* `mysql.sql.crossplane.io/v1alpha1` $
ightarrow$ Manages MySQL resources.
* `mssql.sql.crossplane.io/v1alpha1` $
ightarrow$ Manages Microsoft SQL Server resources.

### Create `crossplane/01-providers.yaml`

Create the `crossplane/` directory in your project root and save the following manifest as `crossplane/01-providers.yaml`:

```yaml
---
# 1. Install provider-helm so Crossplane can deploy Helm charts (such as PostgreSQL)
apiVersion: pkg.crossplane.io/v1
kind: Provider
metadata:
  name: provider-helm
spec:
  package: xpkg.upbound.io/crossplane-contrib/provider-helm:v0.19.0
---
# 2. Install provider-sql so Crossplane can manage PostgreSQL databases and roles
apiVersion: pkg.crossplane.io/v1
kind: Provider
metadata:
  name: provider-sql
spec:
  package: xpkg.upbound.io/crossplane-contrib/provider-sql:v0.16.1
---
# 3. Grant cluster-admin permissions to provider-helm's ServiceAccount
#    (Required so provider-helm can deploy PostgreSQL into the default namespace)
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: provider-helm-cluster-admin
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: cluster-admin
subjects:
  - kind: ServiceAccount
    name: provider-helm
    namespace: crossplane-system
---
# 4. Configure provider-helm to target the local Minikube cluster via In-Cluster credentials
apiVersion: helm.crossplane.io/v1beta1
kind: ProviderConfig
metadata:
  name: default
spec:
  credentials:
    source: InjectedIdentity
```

> [!IMPORTANT]
> **Why is `provider-helm` RBAC created here, while `postgresql.sql.crossplane.io` `ProviderConfig` is created later?**
> Crossplane creates the `ServiceAccount` for `provider-helm` dynamically when the provider package installs. In a fresh cluster, you apply the `Provider` resources first, wait ~30 seconds for their CRDs to become `HEALTHY`, and then apply the `ProviderConfig` objects (which depend on those newly registered CRDs).

### Apply the Providers and Wait for Health

Apply `01-providers.yaml` and watch the provider packages download and register their CRDs:

```bash
kubectl apply -f crossplane/01-providers.yaml
kubectl wait --for=condition=Healthy provider/provider-helm provider/provider-sql --timeout=180s
```

Verify that both providers report `INSTALLED: True` and `HEALTHY: True`:

```bash
kubectl get providers
```

Expected output:

```text
NAME            INSTALLED   HEALTHY   PACKAGE                                                    AGE
provider-helm   True        True      xpkg.upbound.io/crossplane-contrib/provider-helm:v0.19.0   52s
provider-sql    True        True      xpkg.upbound.io/crossplane-contrib/provider-sql:v0.16.1    52s
```

Now that the `helm.crossplane.io` and `postgresql.sql.crossplane.io` CRDs exist in Kubernetes, create `crossplane/01b-provider-configs.yaml` to register the `ProviderConfig` for `provider-helm` and the administrative connection configuration for `provider-sql`:

```yaml
---
# 1. Tell provider-helm to deploy charts into this local Minikube cluster
apiVersion: helm.crossplane.io/v1beta1
kind: ProviderConfig
metadata:
  name: default
spec:
  credentials:
    source: InjectedIdentity
---
# 2. Administrative credentials secret for the PostgreSQL engine deployed in Stage 1
apiVersion: v1
kind: Secret
metadata:
  name: postgres-engine-admin
  namespace: crossplane-system
type: Opaque
stringData:
  username: postgres
  password: "SuperSecretAdminPassword2026!"
  endpoint: postgres-coffee-engine-postgresql.default.svc.cluster.local
  port: "5432"
---
# 3. Tell provider-sql how to connect to the PostgreSQL engine using PostgreSQL protocol
apiVersion: postgresql.sql.crossplane.io/v1alpha1
kind: ProviderConfig
metadata:
  name: default
spec:
  defaultDatabase: postgres
  credentials:
    source: PostgreSQLConnectionSecret
    connectionSecretRef:
      namespace: crossplane-system
      name: postgres-engine-admin
```

Apply the provider configurations:

```bash
kubectl apply -f crossplane/01b-provider-configs.yaml
```

## 6.4 Step 3: Defining Our Custom Database API (`02-xrd.yaml`)

In Platform Engineering, application developers should not need to know Helm chart values, PostgreSQL port numbers, or SQL `GRANT` syntax just to request a database. Instead, you design a clean, self-service API tailored to your organization.

A **`CompositeResourceDefinition` (XRD)** teaches Kubernetes a brand-new resource kind: **`CoffeeDatabase`**.

### Create `crossplane/02-xrd.yaml`

Save the following manifest as `crossplane/02-xrd.yaml`:

```yaml
apiVersion: apiextensions.crossplane.io/v1
kind: CompositeResourceDefinition
metadata:
  # Must follow the pattern: <plural>.<group>
  name: xcoffeedatabases.database.coffeetracker.io
spec:
  group: database.coffeetracker.io
  names:
    kind: XCoffeeDatabase
    plural: xcoffeedatabases
  # claimNames exposes a namespace-scoped "CoffeeDatabase" resource for app teams
  claimNames:
    kind: CoffeeDatabase
    plural: coffeedatabases
  # Defines the secret keys automatically exposed to the application namespace
  connectionSecretKeys:
    - DB_HOST
    - DB_PORT
    - DB_NAME
    - DB_USER
    - DB_PASSWORD
  versions:
    - name: v1alpha1
      served: true
      referenceable: true
      schema:
        openAPIV3Schema:
          type: object
          properties:
            spec:
              type: object
              properties:
                parameters:
                  type: object
                  properties:
                    databaseName:
                      type: string
                      description: "Logical PostgreSQL database name to create"
                      default: "coffee_db"
                    username:
                      type: string
                      description: "Application database user role"
                      default: "coffee_user"
                    password:
                      type: string
                      description: "Application user password written to the K8s Secret"
                    storageSize:
                      type: string
                      description: "Persistent volume size for PostgreSQL data"
                      default: "1Gi"
                  required:
                    - databaseName
                    - username
                    - password
              required:
                - parameters
```

### Key Takeaways from `02-xrd.yaml`

* **`claimNames` (`CoffeeDatabase`):** Creates a namespaced Kubernetes resource (`kind: CoffeeDatabase`) that developers can deploy right alongside their FastAPI pods in the `default` namespace.
* **`connectionSecretKeys`:** Enforces a strict contract. Every `CoffeeDatabase` claim is guaranteed to produce a Kubernetes `Secret` containing the exact five keys (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`) expected by our Python `database.py` module from Chapter 4.
* **`openAPIV3Schema`:** Validates user input at the Kubernetes API server before Crossplane ever runs—preventing typos or missing passwords from breaking deployments.

Apply the XRD:

```bash
kubectl apply -f crossplane/02-xrd.yaml
```

## 6.5 Step 4: Building the Two-Stage Blueprint (`03-composition.yaml`)

Now that Kubernetes recognizes `CoffeeDatabase`, we must tell Crossplane **what to build** when someone submits a `CoffeeDatabase` claim. That is the job of a **`Composition`**.

Our `Composition` orchestrates **four coordinated resources** in a single declarative blueprint:

1. **Resource 1 (`postgres-engine` via `provider-helm`):** Installs the lightweight Bitnami PostgreSQL Helm chart into the `default` namespace with persistence enabled (`1Gi`) and configures the administrative password to match `postgres-engine-admin`.
2. **Resource 2 (`coffee-logical-db` via `provider-sql`):** Uses `postgresql.sql.crossplane.io/v1alpha1` (`kind: Database`) to create the logical database (`coffee_db`) inside the running PostgreSQL instance.
3. **Resource 3 (`coffee-app-role` via `provider-sql`):** Uses `postgresql.sql.crossplane.io/v1alpha1` (`kind: Role`) to create the dedicated application user (`coffee_user`) with login privileges (`login: true`) and password authentication.
4. **Resource 4 (`coffee-app-grant` via `provider-sql`):** Uses `postgresql.sql.crossplane.io/v1alpha1` (`kind: Grant`) to grant full database privileges (`ALL`) on `coffee_db` to `coffee_user`, and publishes the final connection credentials into the target Kubernetes `Secret`.

### Create `crossplane/03-composition.yaml`

Save the following manifest as `crossplane/03-composition.yaml`:

```yaml
apiVersion: apiextensions.crossplane.io/v1
kind: Composition
metadata:
  name: postgres-coffee-composition
  labels:
    provider: local-postgres
spec:
  compositeTypeRef:
    apiVersion: database.coffeetracker.io/v1alpha1
    kind: XCoffeeDatabase
  writeConnectionSecretsToNamespace: crossplane-system
  resources:
    # =========================================================================
    # STAGE 1: Deploy PostgreSQL Server Engine via provider-helm
    # =========================================================================
    - name: postgres-engine
      base:
        apiVersion: helm.crossplane.io/v1beta1
        kind: Release
        metadata:
          name: postgres-coffee-engine
        spec:
          forProvider:
            chart:
              name: postgresql
              repository: https://charts.bitnami.com/bitnami
              version: "15.5.38"
            namespace: default
            values:
              auth:
                postgresPassword: "SuperSecretAdminPassword2026!"
              primary:
                persistence:
                  enabled: true
                  size: 1Gi
                resources:
                  requests:
                    cpu: 100m
                    memory: 128Mi
                  limits:
                    cpu: 500m
                    memory: 256Mi
          providerConfigRef:
            name: default
      patches:
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.storageSize
          toFieldPath: spec.forProvider.values.primary.persistence.size

    # =========================================================================
    # STAGE 2A: Create Logical Database via provider-sql (PostgreSQL)
    # =========================================================================
    - name: coffee-logical-db
      base:
        apiVersion: postgresql.sql.crossplane.io/v1alpha1
        kind: Database
        metadata:
          name: coffee-db
        spec:
          forProvider: {}
          providerConfigRef:
            name: default
      patches:
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.databaseName
          toFieldPath: metadata.name

    # =========================================================================
    # STAGE 2B: Create Application User Role via provider-sql (PostgreSQL)
    # =========================================================================
    - name: coffee-app-role
      base:
        apiVersion: postgresql.sql.crossplane.io/v1alpha1
        kind: Role
        metadata:
          name: coffee-user
        spec:
          forProvider:
            privileges:
              login: true
          providerConfigRef:
            name: default
      patches:
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.username
          toFieldPath: metadata.name
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.password
          toFieldPath: spec.forProvider.passwordSecretRef.key

    # =========================================================================
    # STAGE 2C: Grant Permissions & Publish Connection Secret
    # =========================================================================
    - name: coffee-app-grant
      base:
        apiVersion: postgresql.sql.crossplane.io/v1alpha1
        kind: Grant
        metadata:
          name: coffee-user-grant
        spec:
          forProvider:
            privileges:
              - ALL
            database: coffee_db
            role: coffee_user
          providerConfigRef:
            name: default
      patches:
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.databaseName
          toFieldPath: spec.forProvider.database
        - type: FromCompositeFieldPath
          fromFieldPath: spec.parameters.username
          toFieldPath: spec.forProvider.role
      connectionDetails:
        - name: DB_HOST
          type: FromValue
          value: "postgres-coffee-engine-postgresql.default.svc.cluster.local"
        - name: DB_PORT
          type: FromValue
          value: "5432"
        - name: DB_NAME
          fromFieldPath: spec.parameters.databaseName
        - name: DB_USER
          fromFieldPath: spec.parameters.username
        - name: DB_PASSWORD
          fromFieldPath: spec.parameters.password
```

<details>
<summary>🔍 <strong>Deep Dive: How Patching & Connection Secret Generation Work</strong></summary>

1. **Dynamic Patching (`patches`):** Notice how `fromFieldPath: spec.parameters.databaseName` copies the value requested in the developer's `Claim` directly into `metadata.name` of the PostgreSQL `Database` resource and `spec.forProvider.database` of the `Grant` resource.
2. **Resource Tuning for Laptops:** In Stage 1 (`postgres-engine`), memory limits are capped at `256Mi`. This ensures the PostgreSQL container runs comfortably on your Fedora workstation alongside Minikube, Crossplane, ArgoCD, and Prometheus.
3. **Automatic Secret Creation (`connectionDetails`):** When all four composed resources report `READY=True`, Crossplane aggregates the five `connectionDetails` fields (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`) and automatically writes them into a standard Kubernetes `Secret` inside the namespace where the `Claim` was created.
</details>

Apply the Composition:

```bash
kubectl apply -f crossplane/03-composition.yaml
```

## 6.6 Step 5: Ordering Your Database with a Claim (`04-claim.yaml`)

Everything up to this point (`01-providers.yaml`, `02-xrd.yaml`, `03-composition.yaml`) represents **Platform Engineering** setup—work done once to build the self-service capability.

Now, put on your **Application Developer** hat. To request a complete PostgreSQL database with isolated user credentials and an auto-generated Kubernetes `Secret`, you only need a 15-line YAML file.

### Create `crossplane/04-claim.yaml`

Save the following manifest as `crossplane/04-claim.yaml`:

```yaml
apiVersion: database.coffeetracker.io/v1alpha1
kind: CoffeeDatabase
metadata:
  name: coffee-tracker-db
  namespace: default
spec:
  parameters:
    databaseName: coffee_db
    username: coffee_user
    password: "CoffeeLoverSecurePass2026!"
    storageSize: "1Gi"
  # Tells Crossplane the exact name of the K8s Secret to create in 'default'
  writeConnectionSecretToRef:
    name: coffee-db-secret
```

### Apply the Claim and Trigger Provisioning

```bash
kubectl apply -f crossplane/04-claim.yaml
```

The moment you press Enter, Crossplane begins reconciling the entire chain:
1. `provider-helm` pulls the Bitnami PostgreSQL image and starts `postgres-coffee-engine-postgresql-0` in the `default` namespace.
2. While the PostgreSQL pod is still booting (which typically takes 20–40 seconds), `provider-sql` will temporarily report `SYNCED: True, READY: False` because TCP port `5432` is not yet accepting connections. **This is normal Kubernetes eventual consistency in action!**
3. The second the PostgreSQL pod passes its readiness probe, `provider-sql` connects, executes `CREATE DATABASE coffee_db`, `CREATE ROLE coffee_user`, and `GRANT ALL PRIVILEGES ON DATABASE coffee_db TO coffee_user`, and Crossplane writes `coffee-db-secret` into the `default` namespace.

## 6.7 Step 6: Live Verification with K9s & `kubectl`

Instead of repeatedly typing `kubectl get` commands, open **K9s** to watch Crossplane orchestrate your database infrastructure in real time.

### Launch K9s

Open a terminal window on your Fedora host and run:

```bash
k9s
```

### Four Essential Checks Inside K9s

Use the following K9s keyboard shortcuts to inspect every layer of your provisioned infrastructure:

1. **Watch the PostgreSQL Pod Boot (`:pods` + `Enter`):**
   * Switch to all namespaces by pressing `0`.
   * Look for `postgres-coffee-engine-postgresql-0` in the `default` namespace.
   * Wait until its `STATUS` changes from `ContainerCreating` to `Running` (`1/1` Ready).
   * Press `l` while highlighting the PostgreSQL pod to stream its live startup logs and confirm `database system is ready to accept connections`. Press `Esc` to return.
2. **Inspect Your Custom `CoffeeDatabase` Claim (`:coffeedatabases` + `Enter`):**
   * Type `:coffeedatabases` and press `Enter`.
   * You will see `coffee-tracker-db`. Verify that both **`SYNCED`** and **`READY`** display **`True`**.
3. **Inspect the Managed PostgreSQL SQL Objects (`:databases.postgresql` and `:roles.postgresql`):**
   * Type `:databases.postgresql` and press `Enter` to see the `coffee_db` object managed by `provider-sql`.
   * Type `:roles.postgresql` and press `Enter` to verify `coffee_user` is `READY: True`.
4. **Verify the Auto-Generated Connection Secret (`:secrets` + `Enter`):**
   * Type `:secrets` and press `Enter`, then filter with `/coffee-db-secret`.
   * Highlight `coffee-db-secret` in the `default` namespace and press **`x`** (decode secret).
   * K9s will decrypt and display the five keys generated by Crossplane:
     ```text
     DB_HOST:     postgres-coffee-engine-postgresql.default.svc.cluster.local
     DB_NAME:     coffee_db
     DB_PASSWORD: CoffeeLoverSecurePass2026!
     DB_PORT:     5432
     DB_USER:     coffee_user
     ```
   * Press `Esc` and `:q` + `Enter` whenever you wish to exit K9s.

### Command-Line Verification Alternative

If you prefer verifying via standard CLI commands, run:

```bash
kubectl get coffeedatabases -n default
kubectl get secret coffee-db-secret -n default
```

Expected output:

```text
NAME                SYNCED   READY   CONNECTION-SECRET   AGE
coffee-tracker-db   True     True    coffee-db-secret    2m15s

NAME               TYPE                                  DATA   AGE
coffee-db-secret   connection.crossplane.io/v1alpha1     5      1m40s
```

> [!TIP]
> **Checkpoint 4:** Look at what you just accomplished: you now have a persistent PostgreSQL server running in Minikube, a dedicated `coffee_db` logical database, a least-privilege `coffee_user` role, and a populated `coffee-db-secret`—all created declaratively from a 15-line YAML file without typing a single `CREATE DATABASE` command by hand.

## 6.8 Troubleshooting Common Crossplane Issues

If your `CoffeeDatabase` claim stays in `READY: False` for more than two minutes, use these targeted checks:

* **Issue 1: `provider-sql` reports `connect: connection refused`**
  * *Cause:* The PostgreSQL pod from Stage 1 (`postgres-coffee-engine-postgresql-0`) is still downloading its container image or initializing its persistent volume.
  * *Fix:* Wait 30–60 seconds. Crossplane reconciles automatically every few seconds and will complete the SQL setup once port `5432` opens.
* **Issue 2: `postgres-coffee-engine-postgresql-0` is stuck in `Pending`**
  * *Cause:* Minikube's default storage provisioner addon might not be enabled.
  * *Fix:* Run `minikube addons enable storage-provisioner` and `minikube addons enable default-storageclass`.
* **Issue 3: Inspecting exact error events on a Crossplane resource**
  * *Fix:* Run `kubectl describe database.postgresql.sql.crossplane.io coffee_db` (or press `d` on the resource inside K9s) and check the `Events:` section at the bottom for detailed diagnostics.

> [!NOTE]
> **Database infrastructure is online and credentials are waiting in `coffee-db-secret`!** Proceed to **Chapter 7: Phase 3 — Packaging with Helm**, where you will create a reusable Helm chart that mounts `coffee-db-secret` into your Python FastAPI pods and exposes your application on the cluster network.

---

# 7. Phase 3: Packaging the Coffee Tracker App with Helm

> **From static, brittle YAML manifests to a dynamic, reusable, GitOps-ready application package.**

In Chapter 5, you built a hardened, rootless container image (`coffee-tracker:v1`) using Podman on Fedora and loaded it directly into Minikube's container cache. In Chapter 6, you used Crossplane to declare a `CoffeeDatabase` claim, which automatically provisioned a PostgreSQL server, created a logical database and role, and published the resulting credentials into a Kubernetes `Secret` named `coffee-db-secret`.

Now comes the crucial integration step: **deploying your Python FastAPI application into Kubernetes and wiring it securely to the database credentials generated by Crossplane.**

You *could* write three static Kubernetes YAML files (`deployment.yaml`, `service.yaml`, and `servicemonitor.yaml`) and run `kubectl apply -f`. However, in real-world cloud-native engineering, static manifests quickly become an unmaintainable operational bottleneck. This chapter teaches you how to package your application properly using **Helm**, the industry-standard package manager for Kubernetes.

## 7.1 Why Helm? Solving the Static YAML Maintenance Trap

To understand why Helm exists, consider what happens as your Coffee Tracker evolves from a single local prototype into a multi-environment application:

* **Environment Divergence:** On your Fedora laptop, you want `1` replica using `imagePullPolicy: Never` so Kubernetes uses your local Podman build. In a shared staging or production cluster, you need `3` replicas, `imagePullPolicy: Always`, stricter CPU/memory limits, and a different secret name. With raw YAML, you would be forced to duplicate files and manually edit values across folders—a guaranteed recipe for human error.
* **Atomic Release Lifecycle:** A cloud-native application is rarely a single Kubernetes object. Even our lightweight Coffee Tracker requires a `Deployment` (to manage pods), a `Service` (to route internal network traffic), a `ServiceMonitor` (to tell Prometheus where to scrape metrics), and helper metadata. Raw `kubectl apply` treats these as unrelated objects. Helm bundles them into a single versioned unit called a **Release**, allowing you to install, upgrade, inspect history, or roll back the entire stack with a single command (`helm rollback`).
* **Dynamic Crossplane Integration:** Crossplane generates connection secrets dynamically. By parameterizing the secret name inside Helm's `values.yaml`, your application chart remains completely decoupled from hardcoded infrastructure names. If Crossplane provisions a second database named `coffee-db-staging-secret`, you simply pass a different value at deploy time without touching a single line of deployment logic.
* **GitOps Readiness (ArgoCD):** In Chapter 8, ArgoCD will watch your Git repository and deploy your application automatically. ArgoCD has first-class native support for Helm charts—meaning any commit to `values.yaml` (such as bumping `replicaCount` from `1` to `3`) triggers a clean, auditable, zero-downtime rollout.

```mermaid
flowchart LR
    subgraph Inputs ["Helm Chart Inputs"]
        Chart["📄 Chart.yaml<br/>(Chart Metadata & Version)"]
        Values["⚙️ values.yaml<br/>(User Configuration Knobs)"]
        Templates["📐 templates/*.yaml<br/>(Go-Templated Blueprints)"]
    end

    subgraph Engine ["Helm Templating Engine"]
        Render["⎈ helm template / install<br/>(Merges Values + Templates)"]
    end

    subgraph K8s ["Minikube Kubernetes API"]
        Dep["🚀 Deployment<br/>(Manages FastAPI Pods)"]
        Svc["🌐 Service<br/>(ClusterIP Port 80 -> 8000)"]
        SM["📡 ServiceMonitor<br/>(Prometheus Scrape Target)"]
    end

    Secret[["🔐 Crossplane Secret<br/>(coffee-db-secret)"]]

    Chart --> Render
    Values --> Render
    Templates --> Render

    Render --> Dep
    Render --> Svc
    Render --> SM

    Secret -.->|"Injected via envFrom"| Dep
```

## 7.2 Anatomy of the `coffee-tracker` Helm Chart

Before writing any code, inspect the exact directory layout for our Helm chart inside your repository:

```text
helm/
└── coffee-tracker/
    ├── Chart.yaml                      # Identity card: chart name, description, semantic version
    ├── values.yaml                     # Configuration API: all customizable defaults in one place
    └── templates/                      # Directory containing Go-templated Kubernetes manifests
        ├── _helpers.tpl                # Reusable template partials for standardized labels & names
        ├── deployment.yaml             # Runs FastAPI pods, health probes & injects Crossplane Secret
        ├── service.yaml                # Exposes pods internally via DNS and forwards ports
        └── servicemonitor.yaml         # Configures Prometheus Operator to scrape /metrics
```

Every file in this directory plays a distinct architectural role:

1. **`Chart.yaml`:** Declares that this directory is a valid Helm v2 chart, defines its semantic version (`0.1.0`), and records the application version (`1.0.0`).
2. **`values.yaml`:** Acts as the public configuration interface of your application. Anyone deploying your chart—whether via CLI or ArgoCD—should only ever need to inspect or override `values.yaml`.
3. **`templates/_helpers.tpl`:** A standard Helm best-practice file containing small reusable functions (such as `coffee-tracker.fullname` and `coffee-tracker.labels`) so you never repeat boilerplate metadata across resources.
4. **`templates/deployment.yaml`:** The core workload specification. It defines how many Python pods run, which container image is used, how Kubernetes checks if FastAPI is healthy (`livenessProbe` and `readinessProbe`), and—most importantly—how `coffee-db-secret` is mounted as environment variables.
5. **`templates/service.yaml`:** Provides a stable internal DNS name (`coffee-tracker.default.svc.cluster.local`) and load-balances traffic across all active pods.
6. **`templates/servicemonitor.yaml`:** A Custom Resource belonging to the Prometheus Operator (`monitoring.coreos.com/v1`). When installed, it instructs Prometheus to automatically discover your `Service` and scrape `/metrics` every 15 seconds.

Create the directory structure on your Fedora workstation now:

```bash
mkdir -p helm/coffee-tracker/templates
```

## 7.3 Step 1: Defining Chart Metadata (`Chart.yaml`)

Every Helm chart begins with `Chart.yaml`. Helm refuses to recognize a directory as a chart unless this file exists at its root.

Create `helm/coffee-tracker/Chart.yaml`:

```yaml
apiVersion: v2
name: coffee-tracker
description: A cloud-native Python FastAPI service for logging and analyzing specialty coffee, backed by Crossplane PostgreSQL.
type: application

# The chart version. Increment this whenever you modify templates or values.yaml
# following Semantic Versioning (MAJOR.MINOR.PATCH).
version: 0.1.0

# The version of the Python application packaged inside the container image.
# Informational metadata displayed when running `helm list`.
appVersion: "1.0.0"

keywords:
  - python
  - fastapi
  - postgresql
  - crossplane
  - gitops
  - observability

maintainers:
  - name: Coffee Tracker Engineering Lab
```

### Key Fields Explained

* **`apiVersion: v2`:** Specifies Helm 3 chart format (Helm 2 used `v1`). Always use `v2` for modern Kubernetes clusters.
* **`type: application`:** Distinguishes deployable workloads (`application`) from reusable helper charts (`library`) that contain only template functions and render no Kubernetes resources on their own.
* **`version` vs. `appVersion`:** Beginners frequently confuse these two fields. `version` tracks changes to the **Helm packaging itself** (for example, adding a new environment variable or liveness probe to `deployment.yaml`). `appVersion` tracks the release version of your **Python codebase** inside `app/main.py`. Separating them allows you to fix a Kubernetes configuration bug (`version: 0.1.1`) without pretending you released a new version of Python code (`appVersion: "1.0.0"`).

## 7.4 Step 2: Designing the Configuration Interface (`values.yaml`)

A well-designed `values.yaml` makes your chart effortless to operate locally on Fedora while remaining flexible enough for enterprise environments. Notice how we explicitly configure `pullPolicy: Never` by default so Minikube uses the local `coffee-tracker:v1` image you loaded via Podman in Chapter 5, without attempting to reach Docker Hub.

Create `helm/coffee-tracker/values.yaml`:

```yaml
# Default values for coffee-tracker.
# This is a YAML-formatted file.
# Declare variables to be passed into your templates.

# Number of identical Python FastAPI pods to run.
# In Chapter 8 (ArgoCD), we will scale this from 1 to 3 via Git!
replicaCount: 1

image:
  repository: localhost/coffee-tracker
  # Use 'Never' or 'IfNotPresent' so Minikube uses the local Podman image
  # loaded via `minikube image load coffee-tracker:v1`.
  pullPolicy: Never
  # Overrides the image tag whose default is the chart appVersion.
  tag: "v1"

nameOverride: ""
fullnameOverride: ""

# Crossplane PostgreSQL Integration
# Must match `writeConnectionSecretToRef.name` in crossplane/04-claim.yaml
database:
  secretName: "coffee-db-secret"
  # Optional non-secret overrides if needed
  sslMode: "disable"

# Application runtime settings injected as environment variables
app:
  logLevel: "info"
  environment: "fedora-minikube-lab"

# Pod-level Security Context (Defense in Depth)
# Matches the non-root user (UID 1001) defined in app/Containerfile
podSecurityContext:
  runAsNonRoot: true
  runAsUser: 1001
  runAsGroup: 1001
  fsGroup: 1001

containerSecurityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: false
  capabilities:
    drop:
      - ALL

# Kubernetes Service configuration
service:
  type: ClusterIP
  port: 80
  targetPort: 8000
  portName: http

# Resource Requests and Limits
# Carefully tuned so multiple replicas fit comfortably inside Minikube on a laptop
resources:
  requests:
    cpu: 50m
    memory: 96Mi
  limits:
    cpu: 250m
    memory: 192Mi

# Health Check Probes (FastAPI /health endpoint)
probes:
  liveness:
    path: /health
    initialDelaySeconds: 10
    periodSeconds: 15
    timeoutSeconds: 3
    failureThreshold: 3
  readiness:
    path: /health
    initialDelaySeconds: 5
    periodSeconds: 10
    timeoutSeconds: 3
    failureThreshold: 3

# Prometheus Operator Integration (Chapter 9)
# Can be toggled off if Prometheus CRDs are not yet installed in the cluster
serviceMonitor:
  enabled: false
  interval: 15s
  scrapeTimeout: 10s
  path: /metrics
  labels:
    release: prometheus
```

### Architectural Highlights in `values.yaml`

1. **`image.repository: localhost/coffee-tracker` & `pullPolicy: Never`:** When you build an image locally with Podman on Fedora (`podman build -t coffee-tracker:v1 .`), Podman automatically prefixes local images without a registry domain with `localhost/`. Setting `pullPolicy: Never` guarantees Kubernetes never fails with `ImagePullBackOff` while trying to query external registries over the network.
2. **`database.secretName: "coffee-db-secret"`:** This single parameter forms the bridge between Phase 2 (Crossplane) and Phase 3 (Helm). By keeping it configurable in `values.yaml`, your chart never hardcodes infrastructure state.
3. **`podSecurityContext` & `containerSecurityContext`:** Even on a local development cluster, enforcing `runAsNonRoot: true`, `runAsUser: 1001`, `allowPrivilegeEscalation: false`, and dropping all Linux capabilities (`drop: ["ALL"]`) mirrors production Pod Security Standards (`restricted` profile) and aligns with the non-root user created in your `Containerfile`.
4. **`resources`:** Setting tight memory requests (`96Mi`) and limits (`192Mi`) ensures that when you scale to 3 replicas in Chapter 8, your Python pods consume less than 600 MB of total RAM—leaving plenty of headroom on an 8–12 GB Fedora laptop alongside Crossplane, ArgoCD, and Prometheus.
5. **`serviceMonitor.enabled: false` (initially):** A classic Kubernetes pitfall occurs when a Helm chart tries to create a `ServiceMonitor` before the Prometheus Operator has installed the `monitoring.coreos.com` CustomResourceDefinition (CRD)—causing `helm install` to fail immediately. By exposing `serviceMonitor.enabled` as a boolean toggle, you can deploy the application cleanly in Phase 3, and then flip `enabled: true` via GitOps in Chapter 9 once the monitoring stack is active!

## 7.5 Step 3: Reusable Template Helpers (`templates/_helpers.tpl`)

Files starting with an underscore (`_`) inside `templates/` are never rendered as Kubernetes manifests directly; instead, Helm loads them as reusable template definitions. Using `_helpers.tpl` guarantees consistent naming and standard Kubernetes labels (`app.kubernetes.io/name`, `app.kubernetes.io/instance`, etc.) across your `Deployment`, `Service`, and `ServiceMonitor`.

Create `helm/coffee-tracker/templates/_helpers.tpl`:

```gotemplate
{{/*
Expand the name of the chart.
*/}}
{{- define "coffee-tracker.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "coffee-tracker.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "coffee-tracker.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels applied to all resources
*/}}
{{- define "coffee-tracker.labels" -}}
helm.sh/chart: {{ include "coffee-tracker.chart" . }}
{{ include "coffee-tracker.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels used by Deployment and Service to match Pods
*/}}
{{- define "coffee-tracker.selectorLabels" -}}
app.kubernetes.io/name: {{ include "coffee-tracker.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
```

### Why `selectorLabels` Must Be Isolated
Notice how `coffee-tracker.selectorLabels` contains **only** `app.kubernetes.io/name` and `app.kubernetes.io/instance`, whereas `coffee-tracker.labels` also includes `helm.sh/chart` and `app.kubernetes.io/version`. In Kubernetes, a Deployment's `spec.selector.matchLabels` is **immutable** after creation. If you accidentally included the chart version in `matchLabels`, upgrading your chart from `0.1.0` to `0.1.1` would cause Kubernetes to reject the upgrade! Separating `selectorLabels` from metadata `labels` prevents this failure permanently.

## 7.6 Step 4: The Deployment & Crossplane Secret Wiring (`templates/deployment.yaml`)

`deployment.yaml` is the centerpiece of your Helm chart. It instructs Kubernetes how to run your containerized FastAPI application, verifies its health, enforces security contexts, and wires the PostgreSQL credentials generated by Crossplane directly into the container's environment.

Create `helm/coffee-tracker/templates/deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
spec:
  replicas: {{ .Values.replicaCount }}
  selector:
    matchLabels:
      {{- include "coffee-tracker.selectorLabels" . | nindent 6 }}
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        {{- include "coffee-tracker.selectorLabels" . | nindent 8 }}
    spec:
      securityContext:
        {{- toYaml .Values.podSecurityContext | nindent 8 }}
      containers:
        - name: {{ .Chart.Name }}
          securityContext:
            {{- toYaml .Values.containerSecurityContext | nindent 12 }}
          image: "{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}"
          imagePullPolicy: {{ .Values.image.pullPolicy }}
          ports:
            - name: {{ .Values.service.portName }}
              containerPort: {{ .Values.service.targetPort }}
              protocol: TCP

          # 1. Explicit non-secret configuration
          env:
            - name: APP_ENV
              value: {{ .Values.app.environment | quote }}
            - name: LOG_LEVEL
              value: {{ .Values.app.logLevel | quote }}
            - name: DB_SSLMODE
              value: {{ .Values.database.sslMode | quote }}

          # 2. Automatic injection of Crossplane PostgreSQL connection keys
          # Crossplane populates coffee-db-secret with:
          #   username, password, endpoint, port, database
          envFrom:
            - secretRef:
                name: {{ .Values.database.secretName | quote }}

          # 3. Health Checks so Kubernetes knows when FastAPI is ready for traffic
          livenessProbe:
            httpGet:
              path: {{ .Values.probes.liveness.path }}
              port: {{ .Values.service.portName }}
            initialDelaySeconds: {{ .Values.probes.liveness.initialDelaySeconds }}
            periodSeconds: {{ .Values.probes.liveness.periodSeconds }}
            timeoutSeconds: {{ .Values.probes.liveness.timeoutSeconds }}
            failureThreshold: {{ .Values.probes.liveness.failureThreshold }}

          readinessProbe:
            httpGet:
              path: {{ .Values.probes.readiness.path }}
              port: {{ .Values.service.portName }}
            initialDelaySeconds: {{ .Values.probes.readiness.initialDelaySeconds }}
            periodSeconds: {{ .Values.probes.readiness.periodSeconds }}
            timeoutSeconds: {{ .Values.probes.readiness.timeoutSeconds }}
            failureThreshold: {{ .Values.probes.readiness.failureThreshold }}

          # 4. CPU and Memory Boundaries
          resources:
            {{- toYaml .Values.resources | nindent 12 }}
```

### Deep-Dive: How Crossplane Connects to FastAPI via `envFrom`

Look closely at lines 36–39 in `deployment.yaml`:

```yaml
envFrom:
  - secretRef:
      name: {{ .Values.database.secretName | quote }}
```

Let's trace the exact mechanics of how data flows from Crossplane into your Python code without a single password ever touching Git:

1. **Crossplane Writes the Secret:** In Chapter 6, your Crossplane `Composition` provisioned PostgreSQL and wrote five key-value pairs into the Kubernetes `Secret` named `coffee-db-secret`:
   * `endpoint` $\rightarrow$ `coffee-postgresql.default.svc.cluster.local`
   * `port` $\rightarrow$ `5432`
   * `database` $\rightarrow$ `coffee_db`
   * `username` $\rightarrow$ `coffee_user`
   * `password` $\rightarrow$ `<auto-generated-secure-password>`
2. **Kubernetes Mounts the Secret as Environment Variables:** Because `deployment.yaml` specifies `envFrom: - secretRef: name: "coffee-db-secret"`, the kubelet automatically reads all keys inside `coffee-db-secret` at container startup and injects them into the Linux process environment of your Python container (`endpoint`, `port`, `database`, `username`, `password`).
3. **Python Reads the Environment (`app/database.py`):** When Uvicorn starts `app/main.py`, `os.getenv("endpoint")` (or `DB_HOST` mapped via your database helper) immediately receives the exact internal DNS hostname and password of your PostgreSQL instance.
4. **Zero-Downtime Rolling Updates (`maxUnavailable: 0`):** Notice `strategy.rollingUpdate.maxUnavailable: 0` and `maxSurge: 1`. Whenever you push a new version of your app via ArgoCD, Kubernetes first starts a brand-new pod, waits until its `readinessProbe` (`GET /health`) confirms that FastAPI has successfully connected to PostgreSQL, and **only then** terminates the old pod. Users experience zero dropped requests.

## 7.7 Step 5: Internal Networking & DNS (`templates/service.yaml`)

Kubernetes pods are ephemeral—whenever a pod restarts or scales up, it receives a brand-new internal IP address. A Kubernetes `Service` provides a permanent virtual IP (`ClusterIP`), a predictable internal DNS name, and automatic load balancing across all healthy Coffee Tracker pods.

Create `helm/coffee-tracker/templates/service.yaml`:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
spec:
  type: {{ .Values.service.type }}
  ports:
    - port: {{ .Values.service.port }}
      targetPort: {{ .Values.service.targetPort }}
      protocol: TCP
      name: {{ .Values.service.portName }}
  selector:
    {{- include "coffee-tracker.selectorLabels" . | nindent 4 }}
```

### How Port Translation Works
* **`port: 80` (`service.port`):** Other services inside the cluster (such as Prometheus or an Ingress controller) can reach your app cleanly on standard HTTP port `80` via `http://coffee-tracker.default.svc.cluster.local`.
* **`targetPort: 8000` (`service.targetPort`):** Because our Python container runs as a non-root user (`UID 1001`), Linux prevents it from binding to privileged ports below `1024`. Uvicorn therefore listens on port `8000`. The Kubernetes `Service` transparently translates incoming traffic on port `80` to port `8000` on the target pods.
* **`selector`:** Matches `app.kubernetes.io/name` and `app.kubernetes.io/instance`. Every pod created by `deployment.yaml` carries these exact labels, so Kubernetes automatically registers new replicas into the Service's `Endpoints` table within milliseconds of them passing their `readinessProbe`.

## 7.8 Step 6: Prometheus Discovery Blueprint (`templates/servicemonitor.yaml`)

In Chapter 4, you instrumented FastAPI with `prometheus-fastapi-instrumentator` so that `GET /metrics` exposes live HTTP latency, request counters, and Python runtime statistics. However, Prometheus does not magically know that your new application exists.

When we deploy `kube-prometheus-stack` in Chapter 9, it includes the **Prometheus Operator**, which watches for a custom Kubernetes resource called a `ServiceMonitor`. Wrapping `servicemonitor.yaml` in an `{{- if .Values.serviceMonitor.enabled }}` conditional block allows us to include this monitoring contract inside our Helm chart right now while keeping it safely dormant until Prometheus is installed.

Create `helm/coffee-tracker/templates/servicemonitor.yaml`:

```yaml
{{- if .Values.serviceMonitor.enabled }}
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
    {{- with .Values.serviceMonitor.labels }}
    {{- toYaml . | nindent 4 }}
    {{- end }}
spec:
  selector:
    matchLabels:
      {{- include "coffee-tracker.selectorLabels" . | nindent 6 }}
  namespaceSelector:
    matchNames:
      - {{ .Release.Namespace }}
  endpoints:
    - port: {{ .Values.service.portName }}
      path: {{ .Values.serviceMonitor.path }}
      interval: {{ .Values.serviceMonitor.interval }}
      scrapeTimeout: {{ .Values.serviceMonitor.scrapeTimeout }}
{{- end }}
```

### How `ServiceMonitor` Links Prometheus to Your Pods
1. **`metadata.labels.release: prometheus`:** The Prometheus Operator filters `ServiceMonitor` objects by label so multiple Prometheus instances can coexist in a single cluster. Including `release: prometheus` ensures our monitoring stack immediately adopts this target.
2. **`spec.selector.matchLabels`:** Points directly to our `Service` (`templates/service.yaml`) using the shared `selectorLabels`.
3. **`spec.endpoints`:** Instructs Prometheus to send an HTTP `GET` request to `/metrics` on the `http` port every `15s` across every pod behind the Service.

## 7.9 Hands-On: Linting, Rendering, and Installing Your Helm Chart

Before installing anything into Minikube, always validate your chart syntax and inspect the rendered YAML locally. This catches indentation mistakes or missing template variables in seconds.

### 1. Lint the Chart
Run `helm lint` to check for structural errors and best-practice warnings:

```bash
helm lint ./helm/coffee-tracker
```

Expected output:
```text
==> Linting ./helm/coffee-tracker
[INFO] Chart.yaml: icon is recommended

1 chart(s) linted, 0 chart(s) failed
```

### 2. Dry-Run Template Rendering
Use `helm template` to see the exact Kubernetes YAML manifests that Helm generates from your `values.yaml` without touching the cluster:

```bash
helm template coffee-tracker ./helm/coffee-tracker
```

Verify in the printed output that:
* The `Deployment` image is `localhost/coffee-tracker:v1` with `imagePullPolicy: Never`.
* `envFrom` references `secretRef.name: "coffee-db-secret"`.
* No `ServiceMonitor` is rendered yet (because `serviceMonitor.enabled` is `false`).

### 3. Verify the Crossplane Secret Exists
Confirm that the database secret created in Chapter 6 is present in the `default` namespace before starting the application:

```bash
kubectl get secret coffee-db-secret
```

*(If `coffee-db-secret` is missing, ensure you completed `kubectl apply -f crossplane/04-claim.yaml` from Chapter 6 and that the Crossplane claim status shows `READY: True`.)*

### 4. Install the Helm Release into Minikube
Now deploy your Coffee Tracker application using `helm install`:

```bash
helm install coffee-tracker ./helm/coffee-tracker
```

Expected output:
```text
NAME: coffee-tracker
LAST DEPLOYED: Mon Dec 07 22:30:00 2026
NAMESPACE: default
STATUS: deployed
REVISION: 1
TEST SUITE: None
```

### 5. Live Inspection in K9s and End-to-End API Test
Open **K9s** in your Fedora terminal (`k9s`) and switch to the Pods view (`:pods`):
1. Watch your `coffee-tracker-xxxxxxxxxx-xxxxx` pod transition from `ContainerCreating` $\rightarrow$ `Running` $\rightarrow$ `1/1 Ready`.
2. Highlight the pod and press **`l`** to stream live Uvicorn logs. You should see FastAPI initialize the PostgreSQL connection pool and create the `coffee_logs` table automatically!
3. Press **`Esc`** to return to the pod list, then open a second terminal tab and forward local port `8000` to your new Kubernetes `Service`:

```bash
kubectl port-forward svc/coffee-tracker 8000:80
```

4. Test creating and retrieving a real coffee log stored in Crossplane-managed PostgreSQL:

```bash
# 1. Create a new coffee tasting entry (POST)
curl -X POST http://localhost:8000/coffees \
  -H "Content-Type: application/json" \
  -d '{
    "bean_name": "Kenya AA Nyeri",
    "roastery": "Nordic Roast Lab",
    "brew_method": "Chemex",
    "rating": 5,
    "notes": "Bright blackcurrant acidity with a silky caramel finish"
  }'

# 2. Retrieve all stored entries from PostgreSQL (GET)
curl http://localhost:8000/coffees

# 3. Verify that Prometheus metrics are already being generated
curl http://localhost:8000/metrics | grep http_requests_total
```

> [!TIP]
> **Checkpoint 4:** If `POST /coffees` returns HTTP `201 Created` and `GET /coffees` returns your saved JSON record from PostgreSQL, you have successfully bridged **Podman**, **Kubernetes**, **Crossplane**, **PostgreSQL**, and **Helm**!
>
> **Important Preparation for Chapter 8 (ArgoCD):** Before handing control over to ArgoCD in the next chapter, uninstall this manual Helm release so ArgoCD can adopt and manage the application cleanly from Git without ownership conflicts:
> ```bash
> helm uninstall coffee-tracker
> ```
> *(Leave your Crossplane `CoffeeDatabase` claim running—ArgoCD will adopt it seamlessly!)*

---

# 8. Phase 4: Full Automation (GitOps with ArgoCD)

> **From manual CLI commands to declarative Git-driven operations — making GitHub your single source of truth.**

## 8.1 Why Imperative Commands Do Not Scale

Up to this point in the lab, you have acted as a human deployment engine. Every time you wanted to change something inside your Minikube cluster, you opened a terminal on your Fedora workstation and typed imperative commands:

* `kubectl apply -f crossplane/04-claim.yaml`
* `helm install my-coffee-app ./helm/coffee-tracker`
* `kubectl get pods`

While imperative commands are great for initial learning and rapid prototyping, they introduce serious operational risks in real-world engineering environments:

1. **Configuration Drift:** Suppose a teammate (or you at 2:00 AM during an incident) runs `kubectl scale deployment coffee-tracker --replicas=5` directly against the cluster. Now the live cluster state no longer matches the `replicaCount: 1` stored in your `values.yaml` file. The next time someone runs `helm upgrade`, the cluster unexpectedly drops back to 1 replica, causing an outage.
2. **Lack of Auditability:** Direct `kubectl` commands executed from a developer's laptop leave minimal audit trails. It is difficult to answer *who* changed a setting, *when* they changed it, *why* they changed it, or how to roll back cleanly.
3. **Credential Exposure:** To deploy from a local laptop or traditional CI pipeline (like Jenkins or GitHub Actions pushing to a cluster), external systems require administrative Kubernetes credentials (`kubeconfig`) punched through firewalls.
4. **Fragmented Orchestration:** Right now, your infrastructure (`/crossplane`) and your application (`/helm`) are applied separately. Nothing automatically guarantees that both stay synchronized with the latest version of your repository.

### Enter GitOps and ArgoCD

**GitOps** flips the traditional deployment model inside out. Instead of pushing changes *into* Kubernetes from the outside, you install an autonomous reconciliation agent—**ArgoCD**—*inside* your Kubernetes cluster.

Under GitOps, four core principles govern your entire system:

1. **Declarative:** The entire desired state of your system (both Crossplane database claims and Helm application charts) is described declaratively in YAML files.
2. **Versioned and Immutable:** That desired state is stored in a Git repository, giving you full commit history, pull request reviews, and instant `git revert` rollbacks.
3. **Pulled Automatically:** ArgoCD runs inside Minikube and continuously pulls the desired state from GitHub—no external CI system needs cluster credentials.
4. **Continuously Reconciled:** ArgoCD compares the **Desired State** (Git) against the **Live State** (Minikube) every three minutes (or immediately on manual refresh). If any difference—known as *drift*—is detected, ArgoCD flags the application as `OutOfSync` and automatically heals the cluster back to the exact state defined in Git.

## 8.2 The GitOps Reconciliation Architecture

Before installing ArgoCD, examine how it wraps around everything you built in Chapters 5, 6, and 7:

```mermaid
flowchart LR
    classDef human fill:#2d3436,stroke:#dfe6e9,stroke-width:2px,color:#ffffff
    classDef git fill:#1e272e,stroke:#ff7675,stroke-width:2px,color:#ffffff
    classDef argo fill:#ef7b4d,stroke:#fab1a0,stroke-width:2px,color:#ffffff
    classDef k8s fill:#0984e3,stroke:#74b9ff,stroke-width:2px,color:#ffffff
    classDef data fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#ffffff

    Dev(["👩‍💻 Developer<br/>(Fedora Terminal)"]):::human
    Repo[("🐙 GitHub Fork<br/>/crossplane & /helm")]:::git

    subgraph Minikube ["Minikube Cluster"]
        subgraph ArgoNS ["Namespace: argocd"]
            RepoSrv["📡 argocd-repo-server<br/>(Clones Git & Renders Helm)"]:::argo
            AppCtrl["🔄 argocd-application-controller<br/>(Compares Desired vs. Live)"]:::argo
            ArgoUI["🖥️ argocd-server<br/>(Web UI & CLI API)"]:::argo
        end

        subgraph TargetNS ["Namespace: default"]
            Claim["📜 CoffeeDatabase Claim<br/>(Crossplane)"]:::k8s
            HelmApp["🐍 Coffee Tracker Deployment<br/>(Helm Replicas: 1 -> 3)"]:::k8s
            PG[("🐘 PostgreSQL Pod")]:::data
        end
    end

    Dev -->|"1. Edits values.yaml &<br/>git push"| Repo
    RepoSrv -->|"2. Pulls latest commit"| Repo
    RepoSrv -->|"3. Sends rendered manifests"| AppCtrl
    AppCtrl -->|"4. Syncs Infrastructure"| Claim
    AppCtrl -->|"5. Syncs Application"| HelmApp
    Claim --> PG
    HelmApp <--> PG
    Dev -.->|"6. Watches Sync Live<br/>(localhost:8080)"| ArgoUI
```

Notice how cleanly ArgoCD divides internal responsibilities:
* **`argocd-repo-server`:** Clones your GitHub repository locally inside the cluster and runs `helm template` in memory to turn your Helm chart into plain Kubernetes manifests.
* **`argocd-application-controller`:** The brain of ArgoCD. It continuously compares those rendered manifests against the live objects running in Minikube and applies updates whenever differences appear.
* **`argocd-server`:** Serves the interactive Web UI and REST/gRPC API so you can visualize your entire application topology in your browser.

## 8.3 Step 1: Fork the Repository & Clean Up Imperative Releases

For ArgoCD to track *your* changes when you run `git push`, it must point to a GitHub repository that you own and have write access to.

### 1. Fork the Repository on GitHub
1. Navigate to the main project repository on GitHub in your browser.
2. Click the **Fork** button in the top-right corner and create a fork under your personal GitHub account (e.g., `https://github.com/<YOUR_USERNAME>/cloud-native-coffee-tracker`).
3. Clone your fork onto your Fedora workstation (or update the `origin` remote if you already cloned the upstream repository):

```bash
# Check your current git remote
git remote -v

# If origin points to the upstream template repo, update it to your fork:
git remote set-url origin https://github.com/<YOUR_USERNAME>/cloud-native-coffee-tracker.git
```

### 2. Clean Up Your Manual Helm Release from Chapter 7
In Chapter 7, you installed `my-coffee-app` manually using `helm install`. Before handing ownership over to ArgoCD, uninstall that manual release so ArgoCD can create and own the resources cleanly from scratch without resource ownership conflicts.

*(Note: Keep your Crossplane providers, XRD, Composition, and `CoffeeDatabase` claim running so your PostgreSQL database stays intact—ArgoCD will seamlessly adopt the `CoffeeDatabase` claim!)*

```bash
# Remove the imperative Helm release created in Chapter 7
helm uninstall my-coffee-app

# Verify the Python app pods are terminated while PostgreSQL remains healthy
kubectl get pods
```

Expected output:
```text
NAME                                        READY   STATUS    RESTARTS   AGE
coffee-db-postgresql-0                      1/1     Running   0          25m
```

## 8.4 Step 2: Install ArgoCD on Minikube

We will install ArgoCD into its own dedicated namespace (`argocd`) using the official upstream installation manifests. Because we are running on a local Fedora laptop with limited RAM, we will also apply a lightweight resource-tuning patch immediately afterward so ArgoCD leaves plenty of memory headroom for Prometheus and Grafana in Chapter 9.

### 1. Create the Namespace and Apply ArgoCD Manifests

```bash
# Create the argocd namespace
kubectl create namespace argocd

# Install the official stable ArgoCD components
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
```

### 2. Wait for ArgoCD Pods to Become Ready

Open **K9s** in a second terminal (`k9s -n argocd`) or run `kubectl wait` to monitor the startup of ArgoCD's core pods:

```bash
kubectl wait --for=condition=available deployment   argocd-server   argocd-repo-server   argocd-applicationset-controller   -n argocd   --timeout=300s
```

Verify that all pods in the `argocd` namespace are `Running`:

```bash
kubectl get pods -n argocd
```

Expected output:
```text
NAME                                                READY   STATUS    RESTARTS   AGE
argocd-application-controller-0                     1/1     Running   0          95s
argocd-applicationset-controller-6d8f9b7c4d-x9k2p   1/1     Running   0          95s
argocd-dex-server-5c7b8d9f6-m4n7q                   1/1     Running   0          95s
argocd-notifications-controller-7f8c9d6b5-p2w8r     1/1     Running   0          95s
argocd-redis-5b6c7d8e9-k3j4h                        1/1     Running   0          95s
argocd-repo-server-6e7f8a9b0-v5c6x                  1/1     Running   0          95s
argocd-server-7a8b9c0d1-z1y2w                       1/1     Running   0          95s
```

### 3. Retrieve the Initial Admin Password

During installation, ArgoCD automatically generates a random password for the `admin` user and stores it inside a Kubernetes `Secret` named `argocd-initial-admin-secret`. Extract and decode it with the following command:

```bash
kubectl -n argocd get secret argocd-initial-admin-secret   -o jsonpath="{.data.password}" | base64 -d && echo
```

Copy the printed password string to your clipboard—you will need it to log into the Web UI in the next step.

### 4. Access the ArgoCD Web UI via Port-Forwarding

Start a port-forward tunnel from port `8080` on your Fedora host to port `443` of the `argocd-server` service:

```bash
kubectl port-forward svc/argocd-server -n argocd 8080:443
```

1. Open your browser on Fedora and navigate to **`https://localhost:8080`**.
2. Your browser will display a security warning because ArgoCD uses a self-signed TLS certificate locally. Click **Advanced** $
ightarrow$ **Accept the Risk and Continue**.
3. Log in with:
   * **Username:** `admin`
   * **Password:** *(the decoded string from step 3)*

Leave that terminal window running in the background so the Web UI remains accessible while you work.

## 8.5 Step 3: Understanding `argocd/app-coffee-tracker.yaml`

In ArgoCD, an **`Application`** is a Custom Resource Definition (CRD) that connects two things:
1. **Source:** Where your manifests live (your GitHub repository URL, branch, and folder path).
2. **Destination:** Where those manifests should be deployed (your local Minikube Kubernetes API server and target namespace).

Actually, to keep our separation of concerns crystal clear, we will configure ArgoCD using the **App-of-Apps** or **Dual-Application** pattern inside `argocd/app-coffee-tracker.yaml`—deploying **two** clean ArgoCD `Application` resources in one file:
* **`coffee-database-infra`:** Watches `/crossplane/claim` so your PostgreSQL database claim is declaratively tracked in Git.
* **`coffee-tracker-app`:** Watches `/helm/coffee-tracker` so your Python FastAPI deployment, service, and Prometheus `ServiceMonitor` are continuously reconciled.

*(Note: Organize your `04-claim.yaml` inside `crossplane/claim/04-claim.yaml` or point ArgoCD to the claim file so ArgoCD does not re-apply provider package installations unnecessarily.)*

### Complete `argocd/app-coffee-tracker.yaml` Manifest

Create or inspect `argocd/app-coffee-tracker.yaml` in your repository. **Be sure to replace `<YOUR_USERNAME>` with your actual GitHub username!**

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: coffee-tracker-app
  namespace: argocd
  # Finalizer ensures that deleting this ArgoCD Application also cleans up
  # all Kubernetes resources it created in the target cluster.
  finalizers:
    - resources-finalizer.argocd.argoproj.io
spec:
  project: default

  # 1. SOURCE: Where ArgoCD reads the desired state
  source:
    repoURL: https://github.com/<YOUR_USERNAME>/cloud-native-coffee-tracker.git
    targetRevision: HEAD
    path: helm/coffee-tracker
    helm:
      releaseName: coffee-tracker
      valueFiles:
        - values.yaml

  # 2. DESTINATION: Where ArgoCD deploys the rendered manifests
  destination:
    server: https://kubernetes.default.svc
    namespace: default

  # 3. SYNC POLICY: How ArgoCD automates reconciliation
  syncPolicy:
    automated:
      # Delete resources from Kubernetes if their YAML files are removed from Git
      prune: true
      # Revert manual kubectl edits back to the state defined in Git
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
      - RespectIgnoreDifferences=true
```

### Line-by-Line Breakdown of Key Fields

| Field | Value | Why It Matters |
| :--- | :--- | :--- |
| `metadata.namespace` | `argocd` | ArgoCD `Application` resources must always live in the namespace where the ArgoCD controller runs. |
| `metadata.finalizers` | `resources-finalizer...` | Prevents orphaned pods/services if you later delete the ArgoCD `Application`. |
| `spec.source.repoURL` | `https://github.com/...` | Points to your public GitHub fork. Because it is public, ArgoCD requires zero SSH keys or tokens to pull from it. |
| `spec.source.targetRevision` | `HEAD` | Tracks the latest commit on your repository's default branch (`main`). |
| `spec.source.path` | `helm/coffee-tracker` | Tells ArgoCD that this folder contains a Helm chart (`Chart.yaml` + `values.yaml` + `templates/`). |
| `spec.destination.server` | `https://kubernetes.default.svc` | The internal Kubernetes DNS address referring to the same Minikube cluster where ArgoCD is installed. |
| `syncPolicy.automated.prune` | `true` | If you delete a template from Git, ArgoCD automatically deletes that resource from Minikube. |
| `syncPolicy.automated.selfHeal` | `true` | If someone modifies a deployment manually with `kubectl`, ArgoCD immediately overwrites it back to match Git. |

## 8.6 Step 4: Register the Application with ArgoCD

First, commit and push your updated `argocd/app-coffee-tracker.yaml` (containing your GitHub username) to your fork so GitHub has the exact file:

```bash
git add argocd/app-coffee-tracker.yaml
git commit -m "Configure ArgoCD Application for Coffee Tracker"
git push origin main
```

Now apply `argocd/app-coffee-tracker.yaml` to bootstrap ArgoCD's management of your Helm chart:

```bash
kubectl apply -f argocd/app-coffee-tracker.yaml
```

### Observe the Initial Sync in the ArgoCD UI

Switch to your browser at **`https://localhost:8080`**:

1. You will immediately see a new application card titled **`coffee-tracker-app`**.
2. Watch its status badges transition in real time:
   * **`OutOfSync` (Yellow):** ArgoCD detects that the `Deployment`, `Service`, and `ServiceMonitor` defined in Git do not exist yet in Minikube.
   * **`Syncing` (Blue spinning icon):** ArgoCD applies the rendered Helm templates to Kubernetes.
   * **`Synced` (Green checkmark) & `Healthy` (Green heart):** The Python FastAPI pod starts up, connects to PostgreSQL via `coffee-db-secret`, passes its `/health` readiness probe, and reports healthy!
3. Click directly on the **`coffee-tracker-app`** card to open the **Resource Tree View**. You will see a live visual graph connecting:
   * `coffee-tracker-app` $
ightarrow$ `Deployment (coffee-tracker)` $
ightarrow$ `ReplicaSet` $
ightarrow$ `Pod (coffee-tracker-...)`
   * `coffee-tracker-app` $
ightarrow$ `Service (coffee-tracker)`
   * `coffee-tracker-app` $
ightarrow$ `ServiceMonitor (coffee-tracker)`

## 8.7 Step 5: The Live GitOps Scaling Test (`replicaCount: 1 -> 3`)

Now comes the defining moment of GitOps. You are going to scale your Coffee Tracker API from **1 pod to 3 pods** without running a single `kubectl` or `helm` command.

### 1. Edit `helm/coffee-tracker/values.yaml`

Open `helm/coffee-tracker/values.yaml` in your editor and change `replicaCount` from `1` to `3`:

```yaml
# helm/coffee-tracker/values.yaml
replicaCount: 3

image:
  repository: localhost/coffee-tracker
  tag: "v1"
  pullPolicy: Never
```

### 2. Commit and Push to GitHub

Stage, commit, and push your change to your GitHub fork:

```bash
git add helm/coffee-tracker/values.yaml
git commit -m "Scale coffee-tracker API from 1 to 3 replicas via GitOps"
git push origin main
```

### 3. Trigger or Watch ArgoCD Reconcile

By default, ArgoCD polls GitHub every **180 seconds (3 minutes)**.
* You can either wait up to 3 minutes and watch it happen automatically, **or** click the **Refresh** button at the top of the `coffee-tracker-app` page in the ArgoCD UI to trigger an immediate poll.

### 4. Watch the Magic Happen Across All Tools

Look at what happens simultaneously across your stack:
1. **In the ArgoCD UI:**
   * The status briefly flashes **`OutOfSync`** because Git specifies `replicas: 3` while Kubernetes currently has `replicas: 1`.
   * Within seconds, `selfHeal` / `automated` sync kicks in: ArgoCD patches the `Deployment` to 3 replicas.
   * Two new `Pod` icons appear in the visual tree, pulse yellow (`Progressing`) while passing their `/health` checks, and turn green (`Healthy`).
2. **In K9s (`k9s` in your terminal):**
   * Watch the `default` namespace in real time: three `coffee-tracker-...` pods are now running side-by-side, all sharing the exact same `coffee-db-secret` and reading/writing concurrently to the PostgreSQL database provisioned by Crossplane!
3. **Via `kubectl get pods`:**

```bash
kubectl get pods -l app.kubernetes.io/name=coffee-tracker
```

Expected output:
```text
NAME                              READY   STATUS    RESTARTS   AGE
coffee-tracker-6b8d9f7c4d-4k9m2   1/1     Running   0          12m
coffee-tracker-6b8d9f7c4d-8x7n1   1/1     Running   0          25s
coffee-tracker-6b8d9f7c4d-p3w5v   1/1     Running   0          25s
```

## 8.8 Bonus Experiment: Testing GitOps Self-Healing (Drift Detection)

To experience why `selfHeal: true` is so valuable in production, deliberately introduce **configuration drift** by manually deleting one of your pods or scaling the deployment down with `kubectl`:

```bash
# Manually scale the deployment down to 1 replica behind ArgoCD's back
kubectl scale deployment coffee-tracker --replicas=1
```

Watch the ArgoCD UI (or `k9s`):
1. ArgoCD immediately detects that the live cluster state (`replicas: 1`) violates the Git source of truth (`replicas: 3`).
2. Because `selfHeal: true` is enabled in `argocd/app-coffee-tracker.yaml`, ArgoCD refuses to allow the manual override to persist—it automatically scales the deployment **back up to 3 replicas** within seconds!

> [!IMPORTANT]
> **Checkpoint 4:** Before moving on to Chapter 9, verify that:
> 1. Your `coffee-tracker-app` shows **Synced** (Green) and **Healthy** (Green) in the ArgoCD Web UI.
> 2. Three `coffee-tracker` pods are running simultaneously in `kubectl get pods`.
> 3. Testing `curl http://localhost:8000/coffees` (via `kubectl port-forward svc/coffee-tracker 8000:80`) returns your saved coffee logs seamlessly across load-balanced replicas.

## 8.9 Troubleshooting ArgoCD & GitOps Issues

* **`ComparisonError` / `rpc error: code = Unknown desc = repository not found`:**
  * Make sure your GitHub fork is set to **Public** and that `repoURL` in `argocd/app-coffee-tracker.yaml` has no typos in your username.
* **Application stays `OutOfSync` with `ServiceMonitor` error (`no matches for kind "ServiceMonitor"`):**
  * Remember from Chapter 7 that `ServiceMonitor` is a Custom Resource provided by the Prometheus Operator! In `helm/coffee-tracker/values.yaml`, ensure `serviceMonitor.enabled` is set to `false` until we install `kube-prometheus-stack` in **Chapter 9**—at which point we will flip `serviceMonitor.enabled: true` via `git push`!
* **Port-Forward to `argocd-server` disconnects after inactivity:**
  * Kubernetes port-forwarding can time out if idle. Simply re-run `kubectl port-forward svc/argocd-server -n argocd 8080:443` in your terminal.

> [!NOTE]
> **Ready to see your coffee tastings and cluster performance come alive in real-time charts?** Proceed to **Chapter 9: Phase 5 — Observability & Monitoring with Prometheus & Grafana**, where we deploy `kube-prometheus-stack` via ArgoCD and enable your `ServiceMonitor` using GitOps!

---

# 9. Phase 5: Observability & Monitoring (Prometheus & Grafana)

> **You cannot manage what you cannot measure.** In this final build phase, you will transform your local Minikube cluster from a black box into a glass box—deploying an enterprise-grade, resource-tuned **Prometheus** and **Grafana** stack via **ArgoCD**, scraping custom coffee metrics from your Python FastAPI pods, and building live visual dashboards in your browser.

## 9.1 Why Observability Matters in Cloud-Native Systems

Up to this point, your **Cloud-Native Coffee Tracker** has achieved impressive architectural maturity:
* Your Python API runs inside hardened, rootless **Podman** containers.
* **Crossplane** dynamically provisions your **PostgreSQL** instance and injects credentials via Secrets.
* **Helm** packages your workloads cleanly.
* **ArgoCD** continuously reconciles your cluster state with your GitHub repository.

However, if you deploy this system into production—or even run a load test on your Fedora laptop—a critical blind spot remains: **How do you actually know what is happening inside your system right now?**

Traditional monitoring often relies on simple binary health checks: *"Is the container running? Yes or No."* In distributed Kubernetes environments, binary checks are dangerously insufficient. A pod can report `Status: Running` and pass its TCP port checks while silently experiencing:
* **Latency degradation:** Database queries taking 4 seconds instead of 15 milliseconds because of missing indexes or connection pool exhaustion.
* **Elevated HTTP error rates:** A newly deployed code change returning `500 Internal Server Error` on `POST /coffees` while `GET /health` continues returning `200 OK`.
* **Memory leaks:** Python worker memory steadily climbing toward the Kubernetes `limits.memory` ceiling (`256Mi`), moments before an abrupt `OOMKilled` restart.
* **Business anomalies:** Zero coffee logs recorded over the past two hours despite normal HTTP traffic—indicating a broken frontend form or validation bug.

### The Three Pillars vs. Metrics-First Observability
Modern observability rests on three primary telemetry signals: **Logs** (discrete text events, which you already inspected using `k9s`), **Traces** (end-to-end request journeys across microservices), and **Metrics** (numeric time-series measurements aggregated over intervals).

In this phase, we focus on **Metrics-First Observability** using the undisputed industry standard for Kubernetes: **Prometheus** and **Grafana**.

```mermaid
flowchart LR
    subgraph AppLayer ["Application Layer (Namespace: default)"]
        User(["☕ Coffee Enthusiast<br/>(curl / Browser)"])
        Pod1["🐍 FastAPI Pod 1<br/>(:8000/metrics)"]
        Pod2["🐍 FastAPI Pod 2<br/>(:8000/metrics)"]
        Pod3["🐍 FastAPI Pod 3<br/>(:8000/metrics)"]
        SM["📋 ServiceMonitor<br/>(coffee-tracker)"]
    end

    subgraph MonLayer ["Observability Layer (Namespace: monitoring)"]
        PromOp["⚙️ Prometheus Operator"]
        Prom["🔥 Prometheus Server<br/>(Time-Series DB)"]
        Graf["📊 Grafana UI<br/>(PromQL Visualization)"]
    end

    subgraph GitOps ["GitOps Control"]
        Argo["🔄 ArgoCD<br/>(app-monitoring)"]
    end

    Argo -->|"Deploys & Tunes"| PromOp
    PromOp -->|"Watches CRD"| SM
    PromOp -->|"Configures Scrape Targets"| Prom

    User -->|"POST /coffees<br/>GET /coffees"| Pod1 & Pod2 & Pod3
    Prom -->|"HTTP GET /metrics<br/>(Every 15s)"| Pod1 & Pod2 & Pod3
    Graf -->|"Queries via PromQL"| Prom
```

## 9.2 Understanding the Monitoring Architecture

Before deploying anything, let us demystify how the components inside the `kube-prometheus-stack` collaborate without requiring manual IP configuration.

### 1. The Pull Model (Scraping)
Unlike legacy monitoring agents that require your Python application to push data outward to a central server, **Prometheus uses a Pull Model**. Every 15 seconds (configurable via `scrapeInterval`), the Prometheus server initiates an HTTP `GET` request to the `/metrics` endpoint of each of your FastAPI pods.

Why is the Pull Model superior for Kubernetes?
* Your Python code does not need to know the IP address or DNS name of Prometheus.
* If Prometheus goes down for maintenance, your Python app is completely unaffected—no blocked network threads or dropped push buffers.
* Prometheus immediately knows if a target pod is unreachable (`up == 0`).

### 2. The Prometheus Operator & `ServiceMonitor`
In Chapter 8, you scaled your Coffee Tracker from `1` to `3` replicas. Tomorrow, you might scale it to `5` replicas, and Kubernetes will assign each new pod a brand-new dynamic IP address. Editing a static Prometheus configuration file every time pods scale or restart would violate every principle of cloud-native automation.

This problem is solved by the **Prometheus Operator**, which introduces Kubernetes Custom Resource Definitions (CRDs) specifically for monitoring—most notably the **`ServiceMonitor`** (which you already included in your Helm chart in Chapter 7!).
1. You declare a `ServiceMonitor` object in Kubernetes specifying label selectors (`app.kubernetes.io/name: coffee-tracker`) and a target port (`http` -> `/metrics`).
2. The Prometheus Operator continuously watches the Kubernetes API for `ServiceMonitor` resources.
3. Whenever endpoints behind your `coffee-tracker` Service change (such as scaling from 1 to 3 pods), the Operator automatically regenerates Prometheus's scrape configuration and reloads it zero-downtime.

### 3. Grafana & PromQL
Prometheus stores raw numeric samples labeled with key-value pairs (for example: `http_requests_total{handler="/coffees", method="POST", status="201"} 42`). While Prometheus includes a basic expression browser, **Grafana** connects to Prometheus as a Data Source and executes **PromQL (Prometheus Query Language)** queries to render rich time-series graphs, gauges, heatmaps, and stat panels.

## 9.3 Engineering a Lightweight Monitoring Stack for Fedora Laptops

The official **`kube-prometheus-stack`** Helm chart (maintained by the `prometheus-community`) is the gold standard for Kubernetes monitoring. Out of the box, however, it is sized for multi-node cloud clusters: it deploys Prometheus, Grafana, Alertmanager, `kube-state-metrics`, `node-exporter`, and dozens of recording rules designed for large production environments.

If you install `kube-prometheus-stack` with default values on a personal laptop, it can easily consume **2.5 GB to 4 GB of RAM**, starving your Minikube node alongside ArgoCD, Crossplane, and PostgreSQL.

To keep our entire stack fast, responsive, and comfortable inside an **8–12 GB Fedora workstation**, we apply five deliberate engineering optimizations inside our ArgoCD Application manifest:
1. **Disable Alertmanager (`alertmanager.enabled: false`):** Saves ~150 MB RAM since we are visualizing metrics locally rather than routing PagerDuty/Slack alerts.
2. **Disable `nodeExporter` (`nodeExporter.enabled: false`):** `node-exporter` scrapes low-level host hardware kernel metrics, which often trigger permission issues inside rootless Podman Minikube containers while adding unnecessary overhead.
3. **Disable Admission Webhooks (`prometheusOperator.admissionWebhooks.enabled: false`):** Eliminates TLS certificate generation jobs that can delay ArgoCD synchronization on single-node clusters.
4. **Shorten Retention & Tune Storage (`retention: 2d`):** Keeps time-series data in a lightweight `emptyDir` volume for 48 hours—plenty for local labs without filling your laptop's SSD.
5. **Tighten Memory Requests & Limits:** Explicitly caps Prometheus at `512Mi` RAM and Grafana at `256Mi` RAM so the Linux OOM killer never threatens your core workloads.

## 9.4 Step 1: Deploying `kube-prometheus-stack` via ArgoCD (GitOps)

Staying true to our GitOps philosophy from Chapter 8, we will **not** run imperative `helm install` commands for our monitoring stack. Instead, we will define a second ArgoCD `Application` manifest inside `/argocd/app-monitoring.yaml` and commit it to Git.

### Creating `argocd/app-monitoring.yaml`

Create or verify the file `argocd/app-monitoring.yaml` in your local Git repository with the following exact contents:

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: monitoring-stack
  namespace: argocd
  finalizers:
    - resources-finalizer.argocd.argoproj.io
spec:
  project: default

  # Pull directly from the official Prometheus Community Helm Repository
  source:
    repoURL: https://prometheus-community.github.io/helm-charts
    chart: kube-prometheus-stack
    targetRevision: 65.1.1
    helm:
      releaseName: prometheus
      valuesObject:
        # 1. Disable components not needed for local Fedora learning labs
        alertmanager:
          enabled: false
        nodeExporter:
          enabled: false

        # 2. Tune Prometheus Operator for single-node Minikube
        prometheusOperator:
          admissionWebhooks:
            enabled: false
            patch:
              enabled: false
          tls:
            enabled: false
          resources:
            requests:
              cpu: 50m
              memory: 128Mi
            limits:
              cpu: 250m
              memory: 256Mi

        # 3. Configure Prometheus Server & ServiceMonitor Discovery
        prometheus:
          prometheusSpec:
            retention: 2d
            scrapeInterval: 15s
            # CRITICAL: Allow Prometheus to discover ServiceMonitors across ALL namespaces
            # regardless of Helm release labels!
            serviceMonitorSelectorNilUsesHelmValues: false
            podMonitorSelectorNilUsesHelmValues: false
            resources:
              requests:
                cpu: 100m
                memory: 350Mi
              limits:
                cpu: 500m
                memory: 600Mi

        # 4. Configure Grafana UI & Admin Credentials
        grafana:
          enabled: true
          adminPassword: "coffee-admin-password"
          defaultDashboardsEnabled: true
          sidecar:
            dashboards:
              enabled: true
              label: grafana_dashboard
              labelValue: "1"
          resources:
            requests:
              cpu: 50m
              memory: 128Mi
            limits:
              cpu: 250m
              memory: 256Mi

        # 5. Keep kube-state-metrics lightweight
        kube-state-metrics:
          resources:
            requests:
              cpu: 20m
              memory: 64Mi
            limits:
              cpu: 100m
              memory: 128Mi

  # Deploy into a dedicated 'monitoring' namespace
  destination:
    server: https://kubernetes.default.svc
    namespace: monitoring

  syncPolicy:
    automated:
      prune: true
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
      - ServerSideApply=true
```

### Critical Configuration Highlights Explained

Look closely at three specific lines in `argocd/app-monitoring.yaml`—understanding these will save you hours of debugging in real-world Kubernetes environments:

1. **`serviceMonitorSelectorNilUsesHelmValues: false`:**
   By default, the `kube-prometheus-stack` configures Prometheus to *only* scrape `ServiceMonitor` objects that carry the label `release: prometheus`. Because our `ServiceMonitor` lives inside our separate `coffee-tracker` Helm chart (with label `release: coffee-tracker`), Prometheus would silently ignore our Python pods unless this flag is set to `false`! Setting it to `false` instructs Prometheus to discover every `ServiceMonitor` across all namespaces.
2. **`ServerSideApply=true` in `syncOptions`:**
   The `kube-prometheus-stack` includes massive Custom Resource Definitions (`prometheuses.monitoring.coreos.com`, `alertmanagers.monitoring.coreos.com`) whose metadata exceeds Kubernetes' default 262,144-byte client-side `last-applied-configuration` annotation limit. Enabling `ServerSideApply=true` tells ArgoCD to delegate field ownership management directly to the Kubernetes API server, preventing annotation size errors.
3. **`sidecar.dashboards.enabled: true`:**
   Grafana deploys with a lightweight sidecar container that watches Kubernetes `ConfigMaps` labeled with `grafana_dashboard: "1"`. Any JSON dashboard stored inside such a ConfigMap is automatically imported into Grafana without manual clicking.

## 9.5 Step 2: Applying & Verifying the Monitoring Stack

Now commit your new ArgoCD Application to GitHub and apply it to your Minikube cluster.

### 1. Commit and Push to GitHub
```bash
git add argocd/app-monitoring.yaml
git commit -m "Phase 5: Deploy lightweight kube-prometheus-stack via ArgoCD"
git push origin main
```

### 2. Register the Application with ArgoCD
```bash
kubectl apply -f argocd/app-monitoring.yaml
```

### 3. Watch the Rollout Live in K9s
Open a terminal on your Fedora workstation and launch **K9s**:
```bash
k9s -n monitoring
```

You will see the `monitoring` namespace spring to life over the next 60–90 seconds:
* `prometheus-operator-...` starts first and registers the monitoring CRDs.
* `prometheus-kube-state-metrics-...` begins collecting Kubernetes object states (pod counts, deployment replicas).
* `prometheus-prometheus-grafana-...` initializes the Grafana web server and dashboard sidecar.
* `prometheus-prometheus-prometheus-0` (a `StatefulSet`) starts the core time-series engine.

Wait until all pods in the `monitoring` namespace show `Running` and `READY` (`1/1` or `2/2` for Prometheus and Grafana).

> [!TIP]
> **Checkpoint 1:** Switch to the ArgoCD Web UI (`http://localhost:8080` if port-forwarded) or run `kubectl get applications -n argocd`. Both `coffee-tracker` and `monitoring-stack` should now report **`Synced`** and **`Healthy`**.

## 9.6 Step 3: Verifying That Prometheus Scrapes Your Python App

Before opening Grafana, let us verify that Prometheus has automatically discovered our `coffee-tracker` `ServiceMonitor` and is actively scraping metrics from all running FastAPI pods.

### 1. Open a Port-Forward to Prometheus
In a dedicated terminal tab, forward local port `9090` to the Prometheus service:
```bash
kubectl port-forward svc/prometheus-kube-prometheus-prometheus -n monitoring 9090:9090
```

### 2. Inspect Active Targets in Your Fedora Browser
Open your browser (Firefox or Chrome on Fedora) and navigate to:
```text
http://localhost:9090/targets
```

Scroll down until you find the scrape pool named:
```text
serviceMonitor/default/coffee-tracker/0 (3/3 up)
```

Expand this section. You should see **all three of your Python FastAPI pod IP addresses** listed with:
* **State:** `UP` (green badge)
* **Endpoint:** `http://<pod-ip>:8000/metrics`
* **Last Scrape:** `< 15s ago`
* **Error:** *(empty)*

> [!IMPORTANT]
> **What if your target does not appear under `/targets`?**
> Double-check that your `coffee-tracker` Helm chart includes `templates/servicemonitor.yaml` (from Chapter 7) and that `serviceMonitor.enabled: true` is set in `helm/coffee-tracker/values.yaml`. Because ArgoCD manages `coffee-tracker`, any missing resource will immediately appear in the ArgoCD UI topology tree.

## 9.7 Step 4: Generating Real Coffee Traffic & Custom Metrics

A dashboard with flat zero lines is boring! Let us generate realistic API traffic against our **Coffee Tracker** so Prometheus captures rich HTTP latency histograms, request counters, and custom business metrics.

### 1. Open a Tunnel to Your Coffee Tracker API
In a separate terminal window, forward local port `8000` to your `coffee-tracker` Kubernetes Service:
```bash
kubectl port-forward svc/coffee-tracker -n default 8000:8000
```

### 2. Run a Realistic Tasting & Load Script
Execute the following shell loop from your Fedora terminal. It logs several specialty coffees into PostgreSQL (`POST /coffees`), queries the catalog (`GET /coffees`), and triggers a couple of intentional `404` requests so you can see both successful (`2xx`) and client-error (`4xx`) telemetry in Grafana:

```bash
# 1. Log 5 distinct specialty coffee tastings into PostgreSQL
curl -s -X POST http://localhost:8000/coffees   -H "Content-Type: application/json"   -d '{"bean_name": "Ethiopia Yirgacheffe Kochere", "roastery": "The Barn Berlin", "brew_method": "V60 Pour Over", "rating": 5, "notes": "Bergamot, jasmine, bright citrus finish"}' | jq .

curl -s -X POST http://localhost:8000/coffees   -H "Content-Type: application/json"   -d '{"bean_name": "Colombia Pink Bourbon", "roastery": "Five Elephant", "brew_method": "Aeropress", "rating": 5, "notes": "Juicy blood orange and caramel sweetness"}' | jq .

curl -s -X POST http://localhost:8000/coffees   -H "Content-Type: application/json"   -d '{"bean_name": "Kenya Nyeri AA", "roastery": "Bonanza Coffee", "brew_method": "Chemex", "rating": 4, "notes": "Blackcurrant acidity, clean tea-like body"}' | jq .

curl -s -X POST http://localhost:8000/coffees   -H "Content-Type: application/json"   -d '{"bean_name": "Brazil Fazenda Ambiental", "roastery": "Hoppenworth & Ploch", "brew_method": "Espresso", "rating": 4, "notes": "Roasted hazelnut, dark chocolate, low acidity"}' | jq .

curl -s -X POST http://localhost:8000/coffees   -H "Content-Type: application/json"   -d '{"bean_name": "Guatemala Huehuetenango", "roastery": "Man versus Machine", "brew_method": "French Press", "rating": 3, "notes": "Balanced cocoa, mild red apple"}' | jq .

# 2. Simulate 40 read requests across the load-balanced pods
for i in {1..40}; do
  curl -s http://localhost:8000/coffees > /dev/null
  sleep 0.2
done

# 3. Trigger 3 intentional 404 lookups to test error-rate tracking
for id in 997 998 999; do
  curl -s http://localhost:8000/coffees/$id > /dev/null
done
```

### 3. Inspect Raw Prometheus Metrics Directly
Run a quick `curl` against `/metrics` to see the exact text format Prometheus ingests:
```bash
curl -s http://localhost:8000/metrics | grep -E "http_requests_total|coffee_"
```

You will see output resembling:
```text
# HELP http_requests_total Total number of HTTP requests
# TYPE http_requests_total counter
http_requests_total{handler="/coffees",method="GET",status="2xx"} 40.0
http_requests_total{handler="/coffees",method="POST",status="2xx"} 5.0
http_requests_total{handler="/coffees/{coffee_id}",method="GET",status="4xx"} 3.0
# HELP coffee_tastings_logged_total Total coffee tasting entries created
# TYPE coffee_tastings_logged_total counter
coffee_tastings_logged_total 5.0
```

*(Note: Because Kubernetes load-balances incoming requests across your 3 replicas, querying `/metrics` through `kubectl port-forward` hits one specific pod at a time. Prometheus scrapes **all 3 pods** independently and aggregates their totals seamlessly via PromQL!)*

## 9.8 Step 5: Opening Grafana & Exploring Built-In Dashboards

Now let us open **Grafana** in your browser to visualize both your Kubernetes cluster health and your custom Coffee Tracker analytics.

### 1. Start Port-Forwarding to Grafana
In a terminal tab, run:
```bash
kubectl port-forward svc/prometheus-grafana -n monitoring 3000:80
```

### 2. Log In to the Grafana Web UI
Open your browser and navigate to:
```text
http://localhost:3000
```

Log in using the credentials configured in `argocd/app-monitoring.yaml`:
* **Username:** `admin`
* **Password:** `coffee-admin-password`

### 3. Explore Pre-Built Kubernetes Dashboards
Because we enabled `defaultDashboardsEnabled: true`, Grafana already comes pre-loaded with dozens of industry-standard dashboards:
1. Click the **Menu icon (☰)** in the top-left corner $
ightarrow$ **Dashboards**.
2. Open the **General** folder and click **`Kubernetes / Compute Resources / Namespace (Pods)`**.
3. At the top of the dashboard, select **`namespace: default`**.

Instantly, you will see real-time CPU usage, memory consumption (RSS vs. working set), and network bandwidth broken down across your `coffee-tracker` pods and your Crossplane-provisioned `postgresql` pod!

## 9.9 Step 6: Building Your Custom Coffee Tracker Dashboard

Now let us create a dedicated **Coffee Tracker Business & API Dashboard**—or deploy it declaratively via GitOps using a Kubernetes `ConfigMap`!

### Essential PromQL Queries for Your Coffee Tracker

If you build panels interactively in Grafana (**Dashboards $
ightarrow$ New $
ightarrow$ New Dashboard $
ightarrow$ Add visualization $
ightarrow$ Select `Prometheus`**), use these four battle-tested PromQL queries:

#### Panel 1: Total Coffee Tastings Logged (Stat Panel)
Sums your custom counter across all active replicas, even as pods scale up or down:
```promql
sum(coffee_tastings_logged_total)
```
* **Visualization Type:** `Stat`
* **Unit:** `short` (Label: *"Coffees Logged"*)

#### Panel 2: HTTP Request Rate by Endpoint & Method (Time Series)
Calculates requests per second (RPS) over a 1-minute sliding window, grouped by route and HTTP verb:
```promql
sum by (method, handler) (
  rate(http_requests_total{namespace="default"}[1m])
)
```
* **Visualization Type:** `Time series`
* **Legend:** `{{method}} {{handler}}`

#### Panel 3: 95th Percentile (p95) API Latency (Time Series)
Measures the response time experienced by the slowest 5% of requests—far more revealing than simple averages:
```promql
histogram_quantile(
  0.95,
  sum by (le, handler) (
    rate(http_request_duration_seconds_bucket{namespace="default"}[2m])
  )
)
```
* **Visualization Type:** `Time series`
* **Unit:** `seconds (s)`

#### Panel 4: HTTP Success vs. Error Ratio (Gauge / Pie Chart)
Tracks the percentage of healthy `2xx` responses compared to `4xx`/`5xx` errors:
```promql
sum(rate(http_requests_total{namespace="default", status="2xx"}[5m]))
/
sum(rate(http_requests_total{namespace="default"}[5m])) * 100
```
* **Visualization Type:** `Gauge` (Thresholds: Red `< 95`, Yellow `95–99`, Green `> 99`)
* **Unit:** `Percent (0-100)`

## 9.10 Bonus: Provisioning Your Grafana Dashboard via GitOps (`ConfigMap`)

In true GitOps fashion, dashboards clicked together manually in the Grafana UI vanish if the Grafana pod is recreated without persistent storage. To make your Coffee Tracker dashboard permanent and version-controlled in Git, export it as JSON into `monitoring/coffee-dashboard.json` and wrap it inside a Kubernetes `ConfigMap` inside your Helm chart (`helm/coffee-tracker/templates/grafana-dashboard.yaml`):

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: {{ include "coffee-tracker.fullname" . }}-dashboard
  namespace: monitoring
  labels:
    # Grafana's sidecar automatically detects this label and imports the JSON!
    grafana_dashboard: "1"
data:
  coffee-tracker-dashboard.json: |-
{{ .Files.Get "dashboards/coffee-dashboard.json" | indent 4 }}
```

Whenever you commit dashboard updates to GitHub, **ArgoCD** syncs the `ConfigMap`, Grafana's sidecar detects the updated file within seconds, and your dashboard refreshes automatically in your browser—zero manual imports required!

## 9.11 Summary of Phase 5

Congratulations! You have completed the entire architectural lifecycle of a modern cloud-native platform on your local Fedora workstation:

| Milestone | Accomplished in Phase 5 |
| :--- | :--- |
| **GitOps Monitoring** | Deployed a memory-optimized `kube-prometheus-stack` declaratively via ArgoCD (`argocd/app-monitoring.yaml`). |
| **Dynamic Discovery** | Configured Prometheus Operator to auto-discover FastAPI pods via `ServiceMonitor` without static IPs. |
| **Business + Infra Telemetry** | Combined infrastructure metrics (pod CPU/RAM) with custom Python FastAPI metrics (`coffee_tastings_logged_total`). |
| **Visual Dashboards** | Built PromQL-powered Grafana visualizations and learned how to persist dashboards as Git-managed `ConfigMaps`. |

> [!TIP]
> **Checkpoint 2:** Take a screenshot of your Grafana dashboard showing your Coffee Tracker request rates, p95 latency, and total coffees logged—it makes an awesome centerpiece image for your GitHub repository! Proceed to **Chapter 10: Troubleshooting & Clean-Up** for a complete Fedora debugging handbook and instructions on cleanly suspending your lab environment.

---

# 10. Troubleshooting & Clean-Up

> **Even in a declaratively automated GitOps platform, things break—container images fail to load, databases take extra seconds to boot, SELinux blocks volume mounts, and laptop RAM fills up. Mastering systematic debugging and clean environment teardown is what separates copy-paste beginners from confident cloud-native engineers.**

In Chapters 1 through 9, you built a complete, self-healing, observable Kubernetes platform locally on Fedora Linux—combining **Python (FastAPI)**, **rootless Podman**, **Minikube**, **Helm**, **Crossplane**, **PostgreSQL**, **ArgoCD**, **Prometheus**, **Grafana**, and **K9s**. However, running an enterprise-grade control plane on a single workstation introduces real operational edge cases.

This final chapter gives you a structured **diagnostic runbook** for resolving the most common failure modes on Fedora and Minikube, explains how to keep memory pressure under control when running Crossplane, ArgoCD, and Prometheus simultaneously, and walks you through safe procedures for pausing or completely tearing down your lab environment without leaving orphaned rootless containers or storage artifacts behind.

## 10.1 The Diagnostic Triage Workflow

When a pod refuses to start, a Crossplane claim hangs, or an ArgoCD application turns yellow (`OutOfSync` or `Degraded`), resist the urge to randomly delete and recreate resources. Follow a deterministic four-step triage sequence:

```mermaid
flowchart TD
    Start(["🚨 Symptom Detected<br/>(Pod Error / Sync Failure / Timeout)"]) --> Step1["1. Visual Triage in K9s<br/>Check Pod Status, Restarts & Age"]
    Step1 --> Step2{"What is the<br/>Pod State?"}

    Step2 -->|"ImagePullBackOff /<br/>ErrImageNeverPull"| FixImg["Check Local Image Cache<br/>minikube image ls & pullPolicy"]
    Step2 -->|"CrashLoopBackOff /<br/>Error"| FixCrash["Inspect Container Logs<br/>kubectl logs -p & DB Readiness"]
    Step2 -->|"Pending /<br/>ContainerCreating"| FixPend["Inspect Events & Resources<br/>kubectl describe pod & RAM/PVC"]
    Step2 -->|"Running, but<br/>Unreachable"| FixNet["Check Service & Selectors<br/>kubectl get endpoints & Port-Forward"]

    Step1 --> Step3["3. Check Control Planes<br/>ArgoCD Sync Status & Crossplane CRDs"]
    Step3 --> FixCP["Inspect Conditions<br/>kubectl get managed & describe claim"]

    style Start fill:#e17055,stroke:#fab1a0,color:#fff
    style Step1 fill:#0984e3,stroke:#74b9ff,color:#fff
    style FixImg fill:#6c5ce7,stroke:#a29bfe,color:#fff
    style FixCrash fill:#6c5ce7,stroke:#a29bfe,color:#fff
    style FixPend fill:#6c5ce7,stroke:#a29bfe,color:#fff
    style FixNet fill:#6c5ce7,stroke:#a29bfe,color:#fff
    style FixCP fill:#00b894,stroke:#55efc4,color:#fff
```

### Your Four Essential Diagnostic Commands (CLI & K9s Equivalents)

Before diving into specific errors, keep this quick-reference mapping handy:

| Diagnostic Goal | `kubectl` Command | K9s Keyboard Shortcut | What It Reveals |
| :--- | :--- | :--- | :--- |
| **Overview & Status** | `kubectl get pods -A` | `:pods` then `0` (all namespaces) | Current phase (`Pending`, `Running`, `CrashLoopBackOff`), restart count, and age. |
| **Lifecycle Events** | `kubectl describe pod <name>` | Highlight pod $\rightarrow$ press `d` | Scheduler decisions, volume mount errors, image pull failures, and probe failures. |
| **Current Logs** | `kubectl logs <name>` | Highlight pod $\rightarrow$ press `l` | Standard output/error from your Python FastAPI process or database container. |
| **Previous Crash Logs** | `kubectl logs <name> --previous` | Highlight pod $\rightarrow$ press `p` | Logs from the *crashed* container instance right before Kubernetes restarted it. |

## 10.2 Resolving `ImagePullBackOff` and `ErrImageNeverPull`

### Symptom
When inspecting your `coffee-tracker` pods via `kubectl get pods` or **K9s**, the `STATUS` column displays `ImagePullBackOff` or `ErrImageNeverPull`.

### Root Cause Analysis
Because we deliberately avoided paying for or configuring an external container registry (like Docker Hub or Quay.io), Kubernetes cannot download `localhost/coffee-tracker:v1` from the internet. This error occurs for one of three reasons:
1. **Image Built Only on Fedora Host:** You ran `podman build -t coffee-tracker:v1 .`, which stored the image in your Fedora user's local Podman storage (`~/.local/share/containers/storage`), *not* inside Minikube's internal container runtime.
2. **Wrong `imagePullPolicy`:** Your Helm `values.yaml` uses `pullPolicy: Always`, forcing Kubernetes to query a remote registry even when the image already exists inside Minikube.
3. **Tag Mismatch:** You built `coffee-tracker:v2`, loaded it into Minikube, but forgot to update `image.tag` in `helm/coffee-tracker/values.yaml` (or forgot to commit and push to Git for ArgoCD).

### Step-by-Step Resolution

1. **Check what images currently exist inside Minikube's internal cache:**
   ```bash
   minikube image ls | grep coffee-tracker
   ```
   If this returns empty output, Minikube does not have your image.

2. **Verify the image exists in your Fedora host Podman store:**
   ```bash
   podman images | grep coffee-tracker
   ```

3. **Load the image from Fedora Podman into Minikube:**
   ```bash
   minikube image load localhost/coffee-tracker:v1
   ```
   *(Tip: If `minikube image load` hangs or fails under rootless Podman on certain Fedora kernel updates, use the tar-archive workaround:)*
   ```bash
   podman save localhost/coffee-tracker:v1 -o /tmp/coffee-tracker.tar
   minikube image load /tmp/coffee-tracker.tar
   rm -f /tmp/coffee-tracker.tar
   ```

4. **Verify `pullPolicy` in `helm/coffee-tracker/values.yaml`:**
   Ensure your Helm values explicitly prevent external registry lookups for local tags:
   ```yaml
   image:
     repository: localhost/coffee-tracker
     tag: "v1"
     pullPolicy: IfNotPresent
   ```

5. **Force Kubernetes to re-evaluate the pod:**
   Delete the failing pod so the Deployment controller immediately recreates it using the newly cached image:
   ```bash
   kubectl delete pod -l app.kubernetes.io/name=coffee-tracker
   ```

## 10.3 Resolving `CrashLoopBackOff`

### Symptom
Your `coffee-tracker` pod transitions from `Running` to `Error`, then enters `CrashLoopBackOff` with an incrementing `RESTARTS` counter (`1`, `2`, `3`, ...), waiting exponentially longer (`10s`, `20s`, `40s`, up to `5m`) between restart attempts.

### Root Cause Analysis
`CrashLoopBackOff` is not an error itself—it is Kubernetes telling you that the main process inside your container (`uvicorn main:app`) started and immediately exited with a non-zero exit code. In our stack, the top four culprits are:
1. **Database Race Condition:** Crossplane's `provider-helm` is still booting the PostgreSQL pod while your FastAPI pod starts up and attempts to connect immediately.
2. **Missing or Unpopulated `coffee-db-secret`:** The Crossplane `CoffeeDatabase` claim has not yet reached `READY=True`, so `envFrom` cannot mount `DB_HOST`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME`.
3. **Python Syntax or Import Error:** A typo introduced in `app/main.py` or a missing dependency in `app/requirements.txt`.
4. **Failing Liveness/Readiness Probes:** The HTTP health check `/health` timed out because CPU throttling slowed down Python startup.

### Step-by-Step Resolution

1. **Read the crash logs from the terminated container:**
   ```bash
   kubectl logs -l app.kubernetes.io/name=coffee-tracker --previous
   ```
   Look at the final lines of the Python traceback:
   * If you see `psycopg2.OperationalError: could not translate host name` or `connection refused`, PostgreSQL is still initializing or the secret keys are mismatched.
   * If you see `KeyError: 'DB_PASSWORD'`, the `coffee-db-secret` has not been injected properly.

2. **Verify the Crossplane Secret exists and contains all required keys:**
   ```bash
   kubectl get secret coffee-db-secret -o jsonpath='{.data}' | jq 'keys'
   ```
   *(In K9s: type `:secrets`, highlight `coffee-db-secret`, and press `x` to decode and inspect the values).* Ensure `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` are all present and non-empty.

3. **Check Crossplane Claim and Managed Resource health:**
   ```bash
   kubectl get coffeedatabase
   kubectl get managed
   ```
   Wait until both `SYNCED` and `READY` report `True`. Once PostgreSQL finishes booting, Kubernetes' exponential backoff will automatically restart your Python pod, and it will connect cleanly.

## 10.4 Fedora-Specific Pitfalls: Rootless Podman, SELinux & cgroups v2

Fedora Workstation ships with strict security defaults—**SELinux in `Enforcing` mode**, **`cgroups v2`**, and **rootless Podman**—that make it one of the safest Linux distributions for container workloads, yet occasionally trip up local Kubernetes clusters.

### Issue A: SELinux Permission Denied (`PermissionError: [Errno 13]`)
* **Symptom:** A pod (especially PostgreSQL or Prometheus) fails to write to a `PersistentVolumeClaim` (`hostPath` directory inside Minikube), or `podman build` fails when reading local files.
* **Diagnosis:** Check host audit logs for SELinux AVC denials:
  ```bash
  sudo ausearch -m avc -ts recent
  ```
* **Resolution:**
  * When mounting host directories manually into Podman containers, always append the `:Z` (private unshared label) or `:z` (shared label) volume flag:
    ```bash
    podman run -v ./app:/app:Z localhost/coffee-tracker:v1
    ```
  * Ensure `container-selinux` is up to date on your Fedora host:
    ```bash
    sudo dnf upgrade -y container-selinux podman
    ```

### Issue B: Rootless Podman Socket Inactive After Reboot
* **Symptom:** After rebooting your Fedora laptop, `minikube start` fails with `Cannot connect to the Podman socket` or `dial unix /run/user/1000/podman/podman.sock: connect: no such file or directory`.
* **Resolution:** Enable and start the systemd user socket so it persists across reboots:
  ```bash
  systemctl --user enable --now podman.socket
  systemctl --user status podman.socket
  ```

### Issue C: `inotify` Watch Limits Exhausted (`too many open files`)
* **Symptom:** Pods fail with `failed to create fsnotify watcher: too many open files` when running Crossplane, ArgoCD, and Prometheus together.
* **Root Cause:** Kubernetes controllers and Prometheus file watchers consume Linux `inotify` instances rapidly on single-node clusters.
* **Resolution:** Increase the kernel `inotify` limits permanently on Fedora:
  ```bash
  echo "fs.inotify.max_user_watches=524288" | sudo tee -a /etc/sysctl.d/99-kubernetes.conf
  echo "fs.inotify.max_user_instances=512" | sudo tee -a /etc/sysctl.d/99-kubernetes.conf
  sudo sysctl --system
  ```

### Issue D: Port-Forwarding Drops When Switching Wi-Fi or Suspending Laptop
* **Symptom:** `kubectl port-forward` sessions to ArgoCD (`8080`) or Grafana (`3000`) freeze after your laptop wakes from sleep.
* **Resolution:** `kubectl port-forward` establishes a stateful SPDY/WebSocket stream over the API server that does not auto-reconnect after network suspension. Simply press `Ctrl+C` in those terminal tabs and re-run the port-forward command, or use K9s (`Shift+F` on any pod or service) to re-establish forwards in two keystrokes.

## 10.5 Crossplane & ArgoCD Troubleshooting

### Crossplane Claim Stuck in `READY=False`
If `kubectl get coffeedatabase` shows `SYNCED=True` but `READY=False` for more than 3 minutes:
1. **Inspect all underlying managed resources:**
   ```bash
   kubectl get managed
   ```
   This displays every Helm `Release` and PostgreSQL `Database`/`Role`/`Grant` created by Crossplane.
2. **Describe the specific resource that shows `READY=False`:**
   ```bash
   kubectl describe database.postgresql.sql.crossplane.io <resource-name>
   ```
   Look at the `Events:` section at the bottom. A common message is `cannot connect to PostgreSQL server: dial tcp ... connection refused` during the initial 30 seconds while the PostgreSQL pod is still starting—Crossplane will automatically retry every few seconds until it succeeds.

### ArgoCD Stuck in `Progressing` or `OutOfSync`
1. **Check why ArgoCD considers an application `OutOfSync`:**
   Open the ArgoCD UI (`https://localhost:8080`), click on your application (`coffee-tracker` or `monitoring`), and click the **App Diff** button. It highlights exact line-by-line differences between Git and live Kubernetes state.
2. **Server-Side Diff for CRDs & Helm Charts:**
   Sometimes Kubernetes injects default fields into Crossplane claims or Prometheus `ServiceMonitor` objects that aren't in your Git YAML. Adding `ServerSideApply=true` in `syncOptions` (as configured in Chapters 8 and 9) prevents false-positive drift loops.
3. **Force a Hard Refresh:**
   If ArgoCD hasn't picked up your latest `git push` yet (default polling interval is 3 minutes), click **Refresh $\rightarrow$ Hard Refresh** in the ArgoCD UI or run:
   ```bash
   kubectl patch application coffee-tracker -n argocd \
     --type merge -p '{"metadata": {"annotations": {"argocd.argoproj.io/refresh": "hard"}}}'
   ```

## 10.6 RAM & CPU Management on a Laptop

Running **Minikube + PostgreSQL + Crossplane + ArgoCD + Prometheus + Grafana + FastAPI** simultaneously requires careful memory discipline on an 8 GB to 16 GB notebook.

### Monitoring Real-Time Resource Consumption

1. **Check host-level memory on Fedora:**
   ```bash
   free -h
   ```
   Pay close attention to the **`available`** column—if it drops below `800 MiB`, Linux's `systemd-oomd` (Out-Of-Memory Daemon) may terminate background processes or the Minikube container.

2. **Check container-level CPU and RAM inside Podman:**
   ```bash
   podman stats --no-stream
   ```
   This shows the exact memory footprint of the `minikube` container on your Fedora host.

3. **Check per-pod memory consumption inside Kubernetes:**
   ```bash
   kubectl top pods -A --sort-by=memory
   ```
   *(In K9s: type `:pods`, press `0` for all namespaces, and press `Shift+M` to sort all pods by memory usage from highest to lowest).*

### Practical Memory-Saving Strategies

If your laptop fan spins loudly or RAM gets tight during study sessions:

* **Strategy 1: Scale Down Coffee Tracker Replicas When Not Load-Testing**
  Keep `replicaCount: 1` in `helm/coffee-tracker/values.yaml` (saving ~150 MB RAM compared to 3 replicas).
* **Strategy 2: Pause the Monitoring Stack Temporarily**
  When working specifically on Crossplane or Python code, you can temporarily disable auto-sync on the `monitoring` ArgoCD app and scale Prometheus down to zero:
  ```bash
  kubectl scale statefulset prometheus-monitoring-kube-prometheus-prometheus -n monitoring --replicas=0
  kubectl scale deployment monitoring-grafana -n monitoring --replicas=0
  ```
  When you're ready for dashboards again, simply trigger **Sync** in ArgoCD to restore Prometheus and Grafana automatically!
* **Strategy 3: Tune Minikube Memory Allocation**
  If you have 16 GB of host RAM, allocating `7168 MB` (`7 GB`) to Minikube prevents internal pod evictions while leaving `9 GB` for Fedora GNOME, your browser, and VS Code:
  ```bash
  minikube stop
  minikube config set memory 7168
  minikube start
  ```

## 10.7 Clean-Up: Pausing vs. Full Teardown

When you finish a learning session or complete the entire lab, choose between **pausing** your environment (preserving all databases, dashboards, and ArgoCD state for tomorrow) or performing a **complete teardown** (reclaiming 100% of disk space and RAM).

### Option A: Daily Pause (Recommended Between Study Sessions)

Stopping Minikube halts all Kubernetes containers cleanly without deleting your PostgreSQL data, Crossplane providers, or ArgoCD applications:

```bash
# 1. Stop the Minikube cluster cleanly
minikube stop

# 2. Verify no active Minikube containers are consuming CPU/RAM
podman ps
```

**To resume your lab later:**
```bash
minikube start
```
Within 60–90 seconds, Kubernetes, PostgreSQL, Crossplane, ArgoCD, Prometheus, and your Coffee Tracker pods will automatically wake up and reconcile!

### Option B: Complete Teardown (Reset to Zero)

If you want to start fresh from Chapter 3 or reclaim all disk space (~8–12 GB of container images and volumes) on your Fedora laptop:

```bash
# 1. Delete the Minikube cluster and all associated Podman volumes/networks
minikube delete --all --purge

# 2. Remove locally built Coffee Tracker images from Fedora Podman storage
podman rmi -f localhost/coffee-tracker:v1

# 3. Prune dangling container images, build caches, and unused networks
podman system prune -af --volumes

# 4. Verify Fedora host storage and memory are completely clean
podman images
podman ps -a
free -h
```

> [!TIP]
> **Keep Your GitHub Fork!** Even after running `minikube delete --all --purge`, your entire infrastructure, Helm chart, Crossplane compositions, and ArgoCD manifests remain safely versioned in your GitHub repository. You can spin up a fresh Minikube cluster and restore your entire platform in minutes anytime you want to practice or showcase your work in technical interviews.

## 🎓 Congratulations — Lab Complete!

You have journeyed from an empty terminal on Fedora Linux to operating a complete, self-healing, GitOps-driven cloud-native platform:
* You wrote a twelve-factor **Python FastAPI** service instrumented for observability.
* You packaged it securely into a **rootless Podman** container image.
* You abstracted **PostgreSQL** provisioning behind declarative **Crossplane** claims and compositions.
* You templated application delivery using **Helm**.
* You automated continuous reconciliation and drift healing with **ArgoCD**.
* You inspected live workloads with **K9s** and visualized real-time coffee analytics in **Prometheus** and **Grafana**.

**Next Steps to Expand Your Portfolio:**
* Add a `PUT /coffees/{id}` and `DELETE /coffees/{id}` endpoint to `app/main.py` and track latency histograms in Grafana.
* Configure a second ArgoCD `Application` environment (`staging` vs. `production` namespaces) using Helm value overrides.
* Set up a Prometheus `Alertmanager` rule that triggers when HTTP 5xx error rates exceed 1%.

---

# 11. References & Further Reading  

I. REFERENCES and LINKS:

## 11.1 Foundational Books & Cloud-Native Engineering Guides

1. **Burns, B., Beda, J., Hightower, K., & Evenson, L.** — *Kubernetes: Up and Running: Dive into the Future of Infrastructure* (3rd ed., O'Reilly Media, 2022). Covers core Kubernetes primitives (`Pods`, `Deployments`, `Services`, `Secrets`, probes) and declarative cluster operations.
2. **Davis, C.** — *Cloud Native Patterns: Designing Change-Tolerant Software* (Manning Publications, 2019). Explores Twelve-Factor App design, stateless services, externalized configuration, and resilient distributed architectures.
3. **Beetz, F., & Harrer, S.** — *GitOps and Kubernetes: Continuous Deployment with Argo CD, Jenkins X, and Flux* (Manning Publications, 2021). Provides deep architectural coverage of pull-based reconciliation, drift detection, and declarative application delivery.
4. **Vitale, M.** — *Cloud Native Spring in Action* / **Wiggins, A.** — *The Twelve-Factor App Methodology* (https://12factor.net). Defines the foundational principles for separating config from code (`III. Config`) and treating backing services as attached resources (`IV. Backing Services`).
5. **Walsh, D.** — *Podman in Action: Secure, Rootless Containers for Kubernetes, Microservices, and More* (Manning Publications, 2023). Explains daemonless container execution, Linux user namespaces, SELinux enforcement on Fedora/RHEL, and OCI `Containerfile` best practices.
6. **Brazil, B.** — *Prometheus: Up & Running: Infrastructure and Application Performance Monitoring* (2nd ed., O'Reilly Media, 2023). Covers pull-based metrics scraping, PromQL queries, histogram quantiles, and service discovery.

## 11.2 Official Documentation & Technical Specifications

7. **FastAPI Documentation** — *Async REST APIs, Pydantic Validation, and Lifespan Events*, https://tiangolo.com
8. **PostgreSQL Global Development Group** — *PostgreSQL 16 Documentation: SQL Syntax, Constraints, and Role Management*, https://postgresql.org
9. **Podman Documentation** — *Rootless Containers, `Containerfile` Reference, and Fedora SELinux Integration*, https://podman.io
10. **Minikube Documentation** — *Using the Rootless Podman Driver and `minikube image load`*, https://k8s.io
11. **Kubernetes Documentation** — *Workloads, Services, Secrets, Probes, and Pod Security Standards*, https://kubernetes.io
12. **Helm Documentation** — *Chart Template Guide, `values.yaml` Best Practices, and Release Lifecycle*, https://helm.sh
13. **Crossplane Documentation** — *Composite Resource Definitions (XRDs), Compositions, Claims, `provider-helm`, and `provider-sql`*, https://crossplane.io
14. **ArgoCD Documentation** — *Declarative Setup, Automated Sync Policies (`prune`, `selfHeal`), and Helm Integration*, https://readthedocs.io
15. **K9s Documentation** — *Terminal UI Shortcuts, Resource Views, and Port-Forwarding*, https://k9scli.io
16. **Prometheus Operator & `kube-prometheus-stack`** — *`ServiceMonitor` CRDs and Kubernetes Monitoring Architecture*, https://prometheus-operator.dev
17. **Grafana Documentation** — *Prometheus Data Source, PromQL Visualization Panels, and Sidecar Dashboard Provisioning*, https://grafana.com
18. **Prometheus Python Client & FastAPI Instrumentator** — *Exposing `/metrics` with `Counter`, `Summary`, and RED Golden Signals*, https://github.com

## 11.3 Related Articles & Open-Source Blueprints

19. **OpenGitOps (CNCF Sandbox Project)** — *Principles of GitOps (Declarative, Versioned & Immutable, Pulled Automatically, Continuously Reconciled)*, https://opengitops.dev
20. **Google Site Reliability Engineering (SRE Book)** — *Monitoring Distributed Systems: The Four Golden Signals (Latency, Traffic, Errors, Saturation)*, https://sre.google
21. **Fedora Project Documentation** — *Using Containers with Podman and SELinux on Fedora Workstation*, https://fedoraproject.org


II. 
   * [![Jupyter Notebook | English](https://img.shields.io/badge/Jupyter%20Notebook-English-yellowblue?logoColor=blue&labelColor=yellow)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/c7cc2cd2a5662a9377662f49401e608dc279edf6/PythonContainerizationProject/Project46_CoffeeTrackerApp/Project_46_Cloud_Native_Coffee_Tracker.ipynb)
   * [![Cloud_Native_Coffee_Tracker_Report | English](https://img.shields.io/badge/Cloud_Native_Coffee_Tracker_Report-English-yellowblue?logoColor=blue&labelColor=red)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/c7cc2cd2a5662a9377662f49401e608dc279edf6/PythonContainerizationProject/Project46_CoffeeTrackerApp/Project_46_Cloud_Native_Coffee_Tracker.pdf)

---

# 12. Upcoming Courses & Learning Roadmap

Having completed **Project 46 (Cloud-Native Coffee Tracker)**, you now possess a solid operational command of rootless **Podman**, **Minikube**, **Helm**, **Crossplane**, **PostgreSQL**, **ArgoCD**, **K9s**, **Prometheus**, and **Grafana** on Fedora Linux.

To keep the learning curve approachable and ensure the entire stack runs comfortably within the **8–12 GB RAM** envelope of a personal notebook, we deliberately focused on a single stateful service and relational persistence. In the upcoming courses in this open-source Fedora Cloud-Native series, we expand into **multi-service architectures**, **Internal Developer Platforms (IDPs)**, **scheduled data pipelines**, and **S3-compatible object storage with MinIO**.

```mermaid
flowchart LR
    classDef done fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#ffffff
    classDef next fill:#0984e3,stroke:#74b9ff,stroke-width:2px,color:#ffffff

    P1["✅ Course 1 (Project 46)<br/>Cloud-Native Coffee Tracker<br/>(Foundations & GitOps)"]:::done
    P2["🔜 Course 2<br/>Microservices URL-Shortener<br/>(Umbrella Charts & Ingress)"]:::next
    P3["🔜 Course 3<br/>Self-Service Dev-Env-as-a-Service<br/>(Platform Engineering & RBAC)"]:::next
    P4["🔜 Course 4<br/>Weather & Sensor Data Lakehouse<br/>(CronJobs, PostgreSQL & MinIO S3)"]:::next

    P1 --> P2 --> P3 --> P4
```

---

## 🚀 Course 2: Distributed URL-Shortener with Click Analytics 
#### *(Focus: Microservices & Umbrella Charts, Multi-Stage Podman, Umbrella Helm, MinIO Storage)*

![Focus](https://img.shields.io/badge/Focus-Microservices-1F6FEB?style=for-the-badge)
![Podman](https://img.shields.io/badge/Podman-Multi--Stage_Builds-892CA0?logo=podman&logoColor=white&style=for-the-badge)
![Helm](https://img.shields.io/badge/Helm-Umbrella_Chart-0F1689?logo=helm&logoColor=white&style=for-the-badge)
![Storage](https://img.shields.io/badge/Storage-MinIO-C72E49?logo=minio&logoColor=white&style=for-the-badge)

Real-world cloud applications rarely consist of a single API container. In **Course 2**, you transition from a single-service architecture to decoupled microservices communicating across Kubernetes networks.

* **Python Microservices (`Redirect` + `Analytics`):** Build two independent FastAPI services—a low-latency **Redirect Service** that resolves short links and an **Analytics Service** that asynchronously records click counts, user agents, and timestamps into PostgreSQL.
* **Podman Multi-Stage Builds:** Master multi-stage `Containerfiles` on Fedora to strip build dependencies and produce ultra-compact, hardened runtime images for both services.
* **Kubernetes Networking & Ingress:** Configure Minikube `Ingress` controllers and local DNS routing (`short.local`) alongside `ConfigMaps` to route external HTTP paths cleanly between services.
* **Helm Umbrella Charts:** Design a parent **Umbrella Chart** managing two dependent sub-charts (`redirect-chart` and `analytics-chart`) as a single versioned release.
* **Crossplane, SQL & MinIO Object Storage:** Extend your Crossplane `Composition` so claiming a `ShortenerBackend` provisions a PostgreSQL instance, declaratively initializes the `urls` and `clicks` tables via `provider-sql`, and creates a local **MinIO S3 bucket** for archiving compressed click-stream audit logs.

---

## 🏗️ Course 3: Self-Service "Dev-Environment-as-a-Service" 
#### *(Focus: Platform Engineering & Internal Developer Platforms, Rich CLI, RBAC, Crossplane IDP)*

![Focus](https://img.shields.io/badge/Focus-Platform_Engineering-6E40C9?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-Rich_CLI-3776AB?logo=python&logoColor=white&style=for-the-badge)
![Kubernetes](https://img.shields.io/badge/Kubernetes-RBAC-326CE5?logo=kubernetes&logoColor=white&style=for-the-badge)
![Crossplane](https://img.shields.io/badge/Crossplane-IDP-EF7474?logo=crossplane&logoColor=white&style=for-the-badge)

In **Course 3**, you step into the shoes of a **Platform Engineer** building an Internal Developer Platform (IDP)—the exact enterprise use case Crossplane was created to solve.

* **Python Demo App & Interactive CLI Tutor (`rich` + `kubernetes`):** Deploy a sample collaborative Task Board while building an interactive Python CLI tutor using `rich` and the official `kubernetes` Python client. After each chapter, the CLI inspects your cluster live and validates your progress (*"Checking Pod readiness... ✅"*, *"Verifying Crossplane XRD status... ✅"*).
* **Multi-Tenancy, RBAC & ResourceQuotas:** Implement namespace isolation, Role-Based Access Control (`Roles` and `RoleBindings`), and `ResourceQuotas` so sandbox environments cannot exhaust your Fedora notebook's RAM or CPU.
* **Full-Stack Crossplane Abstraction (`AppEnvironment`):** Engineer an advanced `CompositeResourceDefinition` (`AppEnvironment`). When a developer submits a minimal YAML manifest specifying `size: small` and `database: true`, Crossplane orchestrates four layers automatically:
  1. Provisions an isolated target `Namespace` with enforced `ResourceQuotas`.
  2. Spins up a dedicated **PostgreSQL** instance via `provider-helm` and `provider-kubernetes`.
  3. Initializes the application database, user role, and **MinIO S3** artifact bucket via `provider-sql` and S3 providers.
  4. Deploys the pre-configured Python application wired to all generated connection `Secrets`.

---

## 🌦️ Course 4: Local Weather & Sensor Data Collector 
#### *(Focus: Scheduled CronJobs, Persistence & Data Lakehouse, CronJobs, MinIO S3, Grafana Analytics)*

![Focus](https://img.shields.io/badge/Focus-Data_Lakehouse-0E8A7D?style=for-the-badge)
![Kubernetes](https://img.shields.io/badge/Kubernetes-CronJobs-326CE5?logo=kubernetes&logoColor=white&style=for-the-badge)
![Storage](https://img.shields.io/badge/Storage-MinIO_S3-C72E49?logo=minio&logoColor=white&style=for-the-badge)
![Grafana](https://img.shields.io/badge/Grafana-Analytics-F46800?logo=grafana&logoColor=white&style=for-the-badge)

**Course 4** shifts focus to automated background ingestion, scheduled workloads, and hybrid relational/object persistence—running 100% locally and free on Fedora.

* **Python Ingestion Worker & Analytics Dashboard:** Build a scheduled Python collector that fetches live meteorological data from free public weather APIs (or simulates IoT sensor streams), writes structured time-series readings into PostgreSQL, and exports daily **Parquet/CSV snapshots** to object storage.
* **Podman Networks & Multi-Image Testing:** Build separate `weather-worker` and `weather-dashboard` container images and test inter-container communication locally using rootless `podman network` before deploying to Kubernetes.
* **Kubernetes `CronJobs` & Persistent Volumes:** Run the ingestion worker as a scheduled Kubernetes `CronJob` while serving the analytics UI via a continuously running `Deployment`.
* **Parameterized Helm Schedules:** Expose cron schedules (e.g., `*/5 * * * *`), API endpoints, retention policies, and database credentials cleanly through Helm templates.
* **Crossplane Lifecycle Management with PostgreSQL & MinIO:** Use Crossplane to manage both relational SQL schemas/roles (`provider-sql`) and a self-hosted **MinIO S3 bucket**—demonstrating how modern data platforms pair transactional SQL databases with S3-compatible object storage for backups, raw logs, and analytical artifacts.

---

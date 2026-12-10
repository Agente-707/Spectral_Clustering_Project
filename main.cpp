#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <string>

using namespace std;

int main() {
    // 1. Cargar imagen
    int w, h, canales;
    unsigned char* datos = stbi_load("dibujo.png", &w, &h, &canales, 1);

    if (!datos) {
        cerr << "Error: " << stbi_failure_reason() << "\n";
        return 1;
    }

    const int COLAS = w;
    const int FILAS = h;
    const int N     = FILAS * COLAS;

    cout << "Imagen detectada: " << COLAS << " x " << FILAS
         << "  ->  N = " << N << " nodos\n\n";

    vector<int> img(N);
    for (int i = 0; i < N; ++i) img[i] = datos[i];
    stbi_image_free(datos);

    // 2. Construir matriz de adyacencia A
    auto id = [COLAS](int y, int x) { return y * COLAS + x; };
    vector<vector<double>> A(N, vector<double>(N, 0.0));

    int dy[8] = {-1,-1,-1, 0,0, 1,1,1};
    int dx[8] = {-1, 0, 1,-1,1,-1,0,1};
    
    // AJUSTE 1: Volvemos al sigma 40.0 para que detecte los bordes
    double sigmaI = 40.0, sigmaX = 1.5; 

    int numAristas = 0;

    for (int y = 0; y < FILAS; ++y) {
        for (int x = 0; x < COLAS; ++x) {
            int i = id(y, x);
            for (int k = 0; k < 8; ++k) {
                int yy = y + dy[k], xx = x + dx[k];
                if (yy < 0 || yy >= FILAS || xx < 0 || xx >= COLAS) continue;
                int j = id(yy, xx);
                if (j <= i) continue;

                double dI  = double(img[i]) - double(img[j]);
                double dX2 = double(dx[k]*dx[k] + dy[k]*dy[k]);
                double wt  = exp(-(dI*dI)/(2*sigmaI*sigmaI)
                                 - dX2/(2*sigmaX*sigmaX));
                if (wt < 1e-6) wt = 0.0;

                A[i][j] = wt;
                A[j][i] = wt;
                if (wt > 0.0) numAristas++;
            }
        }
    }

    // 3. Construir matriz de grados D
    vector<double> grados(N, 0.0);
    vector<vector<double>> D(N, vector<double>(N, 0.0));

    for (int i = 0; i < N; ++i) {
        double suma = 0.0;
        for (int j = 0; j < N; ++j) suma += A[i][j];
        grados[i]  = suma;
        D[i][i]    = suma;
    }

    // 4. Resumen en consola
    long long maxAristas = 1LL * N * (N - 1) / 2;

    cout << "=== Resumen del grafo ===\n";
    cout << "Nodos (N):            " << N << "\n";
    cout << "Aristas con peso > 0: " << numAristas << "\n";
    cout << "Densidad:             "
         << fixed << setprecision(2) << (100.0 * numAristas / maxAristas) << " %\n\n";

    // 5. Exportar matrices a CSV
    ofstream csvA("matriz_A.csv");
    csvA << fixed << setprecision(4);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (j > 0) csvA << ",";
            csvA << A[i][j];
        }
        csvA << "\n";
    }
    csvA.close();

    ofstream csvD("matriz_D.csv");
    csvD << fixed << setprecision(4);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (j > 0) csvD << ",";
            csvD << D[i][j];
        }
        csvD << "\n";
    }
    csvD.close();

    // Exportar grafo.dot (Graphviz)
    ofstream dot("grafo.dot");
    dot << "graph G {\n";
    dot << "  layout=neato;\n";
    dot << "  node [shape=box, style=filled, fontsize=8, width=0.35, height=0.35, penwidth=0.5];\n";
    for (int y = 0; y < FILAS; ++y) {
        for (int x = 0; x < COLAS; ++x) {
            int i   = id(y, x);
            int v   = img[i];
            int gris = (v * 100) / 255;
            string colorTexto = (v < 128) ? "white" : "black";
            dot << "  " << i << " [label=\"" << i << "\", fillcolor=\"gray" << gris << "\", fontcolor=\"" << colorTexto << "\", pos=\"" << x << "," << -y << "!\"];\n";
        }
    }
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            if (A[i][j] > 0.05)
                dot << "  " << i << " -- " << j << " [penwidth=" << (A[i][j] * 3.0) << "];\n";
    dot << "}\n";
    dot.close();

    // 6. Construir matriz Laplaciana (L) usando Eigen
    Eigen::MatrixXd A_eigen(N, N);
    Eigen::MatrixXd D_eigen(N, N);

    for(int i=0; i<N; i++){
        for(int j=0; j<N; j++){
            A_eigen(i,j) = A[i][j];
            D_eigen(i,j) = D[i][j];
        }
    }

    Eigen::MatrixXd L = D_eigen - A_eigen;

    // Exportar la matriz L
    ofstream csvL("matriz_L.csv");
    csvL << fixed << setprecision(4);
    for(int i=0; i<N; i++){
        for(int j=0; j<N; j++){
            if(j>0) csvL << ",";
            csvL << L(i,j);
        }
        csvL << "\n";
    }
    csvL.close();

    // 7. Descomposición espectral (Fiedler)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(L);
    if(solver.info() != Eigen::Success){
        cerr << "Error al calcular los autovalores y autovectores de L.\n";
        return 1;
    }

    double lambda2 = solver.eigenvalues()(1);
    Eigen::VectorXd fiedler = solver.eigenvectors().col(1);

    cout << "<<< Analisis espectral >>>\n";
    cout << setprecision(6);
    cout << "  lambda_1 (menor):   " << solver.eigenvalues()(0) << "\n"; 
    cout << "  lambda_2 (Fiedler): " << lambda2 << "\n"; 

    // ---------------------------------------------------------
    // AJUSTE 2: REGLA DE ORIENTACIÓN POR BORDES
    // ---------------------------------------------------------
    int bordePos = 0, bordeNeg = 0;
    for(int i=0; i<N; i++) {
        int y = i / COLAS;
        int x = i % COLAS;
        // Si el píxel está en el borde de la imagen
        if (y == 0 || y == FILAS-1 || x == 0 || x == COLAS-1) {
            if (fiedler(i) >= 0.0) bordePos++;
            else bordeNeg++;
        }
    }
    
    // Si el lado positivo toca más el borde, es porque es el fondo.
    bool positivoEsFondo = (bordePos > bordeNeg);
    
    cout << "  Pixeles de borde (+): " << bordePos << "\n";
    cout << "  Pixeles de borde (-): " << bordeNeg << "\n";
    cout << "  Objeto asignado al lado: " << (positivoEsFondo ? "NEGATIVO" : "POSITIVO") << "\n\n";
    // ---------------------------------------------------------

    ofstream csvFiedler("vector_fiedler.csv");
    ofstream csvBinario("mascara_binaria.csv");
    ofstream csvMascara("mascara.csv");

    csvFiedler << "nodo,y,x,valor_fiedler,grupo\n";
    csvFiedler << fixed << setprecision(16);

    // 8. Construir máscara aplicando la orientación
    for(int i=0; i<N; i++){
        int y = i / COLAS;
        int x = i % COLAS;
        int grupo;
        char mascara;
        int bin;

        // AJUSTE 3: Aplicar la regla para definir qué es objeto y qué es fondo
        if(fiedler(i) >= 0.0){
            if (positivoEsFondo) {
                grupo = 1; bin = 0; mascara = '.'; // Fondo
            } else {
                grupo = 2; bin = 1; mascara = '#'; // Objeto
            }
        } else {
            if (positivoEsFondo) {
                grupo = 2; bin = 1; mascara = '#'; // Objeto
            } else {
                grupo = 1; bin = 0; mascara = '.'; // Fondo
            }
        }

        if (x > 0) csvBinario << ",";
        csvBinario << bin;
        if (x == COLAS-1) csvBinario << "\n";

        if (x > 0) csvMascara << ",";
        csvMascara << mascara;
        if (x == COLAS-1) csvMascara << "\n";

        csvFiedler << i << "," << y << "," << x << "," << fiedler(i) << "," << grupo << "\n";
    }
    csvFiedler.close();
    csvBinario.close();
    csvMascara.close();

    cout << " Archivos generados:\n";
    cout << "  matriz_A.csv         -> Matriz de adyacencia ponderada (" << N << "x" << N << ")\n";
    cout << "  matriz_D.csv         -> Matriz de grados diagonal   (" << N << "x" << N << ")\n";
    cout << "  matriz_L.csv         -> Matriz laplaciana    (" << N << "x" << N << ")\n";
    cout << "  vector_fiedler.csv   -> Vector de Fiedler y grupo por nodo\n";
    cout << "  mascara.csv          -> Dibujo ASCII de tu objeto y fondo\n";
    cout << "  grafo.dot            -> Visualizacion en Graphviz (motor 'neato')\n";
    
    return 0;
}
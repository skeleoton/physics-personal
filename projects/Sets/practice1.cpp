#include <iostream>
#include <vector>

int main() {
	int rows;
	int columns;
	int rowvalue;
	int columnvalue;

	std::cout<< "Specify rows: ";
	std::cin>> rows;
	std::cout<< "Rows: " << rows << '\n';


	std::cout<< "Specify columns: ";
	std::cin>> columns;
	std::cout<< "Columns: " << columns << '\n';
	
	int both = rows * columns;
	std::vector<std::vector<int>> element(both, std::vector<int>(2));
	
	std::cout<< "Your matrix has " << both << " elements!\n";
	
	for (int i=0; i<both; i++) {
		std::cout<<"Row value for element "<<i<<": ";
		std::cin>>rowvalue;

		std::cout<<"Column value for element "<<i<<": ";
		std::cin>>columnvalue;

		element[i][0]=rowvalue;
		element[i][1]=columnvalue;
	}

	for (int i=0; i < element.size(); i++) {
		std::cout<<element[i][0] <<" "<< element[i][1] << '\n';
	}

	return 0;
}
